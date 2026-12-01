"""使用短合成工况检查实现；不会执行论文的完整训练，也不会生成论文结果。"""
from pathlib import Path
from dataclasses import replace
import contextlib
import csv
import io
import json
import math
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import train_mix_ts_sac as m


HERE = Path(__file__).resolve().parent


@contextlib.contextmanager
def settings(**values):
    old = {name: getattr(m, name) for name in values}
    for name, value in values.items():
        setattr(m, name, value)
    try:
        yield
    finally:
        for name, value in old.items():
            setattr(m, name, value)


def synthetic_cycles():
    # Deliberately different lengths; all cases stay on the actual Prius model.
    return [m.CycleData(m.CycleSpec(name, HERE / (name+'.synthetic')),
                       [m.CyclePoint(float(t), 8.0 + .05*math.sin(t)) for t in range(n+1)],
                       {'name': name, 'duration_s': n, 'synthetic_test_only': True})
            for name,n in zip(m.TRAIN_STEP_FRACTIONS, [4,3,5,6])]


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        m.load_vehicle_model()

    def test_real_data_against_table_3(self):
        cycles, report = m.load_dataset(m.DATA_DIRECTORY)
        self.assertTrue(report['ok'],report['errors'])
        self.assertEqual(len(cycles), 8)
        self.assertEqual({c.spec.name for c in cycles}, {'WLTC','CITY','MOUNTAIN','HIGHWAY','NEDC','UDDS','HWFET','US06'})
        for c in cycles:
            self.assertEqual(len(c.points)-1, c.spec.expected_duration_s)
            self.assertLess(abs(c.metadata['distance_km']-c.spec.expected_distance_km), .00051)

    def test_public_units_interpolation_and_negative_clip(self):
        with tempfile.TemporaryDirectory(dir=HERE) as d:
            p = Path(d)/'cycle.csv'
            p.write_text('t,v\n5,-10\n7,10\n', encoding='utf-8')
            c = m.load_cycle(m.CycleSpec('test', p, speed_unit='mph'))
            np.testing.assert_allclose([x.time_s for x in c.points], [0,1,2])
            np.testing.assert_allclose([x.speed_m_s for x in c.points], [0,0,4.4704])
            p.write_text('t,v\n5,0\n5,1\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '严格递增'):
                m.load_cycle(m.CycleSpec('test', p))
            p.write_text('t,v\n0,0\n1,nan\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'NaN'):
                m.load_cycle(m.CycleSpec('test', p))
            p.write_text('t,v\n0,0\n2,1\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '时间间隔不是1s'):
                m.load_cycle(m.CycleSpec('test', p, prevalidated_1s=True))

    def test_wrong_highway_geometry_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=HERE) as d:
            p = Path(d)/'wrong.csv'
            p.write_text('t,v\n0,120\n1,120\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '与论文1035s不符'):
                m.load_cycle(m.CycleSpec('HIGHWAY', p, expected_duration_s=1035))

    def test_paper_mixture_is_step_weighted(self):
        cycles = [m.CycleData(m.CycleSpec(n,HERE/n),[None]*(steps+1),{})
                  for n,steps in zip(m.TRAIN_STEP_FRACTIONS,[1800,750,1043,1035])]
        p = m.mixed_training_protocol(cycles)
        np.testing.assert_allclose(list(p['episode_sampling_probabilities'].values()),
                                   [.23440,.56256,.10113,.10191], atol=5.1e-6)
        rates = np.array(list(p['episode_sampling_probabilities'].values()))*np.array([1800,750,1043,1035])
        np.testing.assert_allclose(rates/rates.sum(), [.4,.4,.1,.1])
        self.assertEqual(p['total_training_steps'], 540000)
        self.assertEqual(p['evaluation_interval_steps'], 9000)
        self.assertNotIn('HWFET', p['cycle_steps'])
        self.assertNotIn('US06', p['cycle_steps'])

    def test_uniform_replay_round_trip_and_raw_action(self):
        with settings(BATCH_SIZE=4):
            for kind in [m.UniformReplay]:
                r = kind(7)
                for i in range(11):
                    r.add([i,0,.6],[-.4,.03],-i,[i+1,0,.6],False,True)
                restored = kind(7)
                restored.load_state_dict(r.state_dict())
                batch = restored.sample(torch.device('cpu'))
                self.assertTrue(torch.all(batch['done']==0))
                self.assertTrue(torch.allclose(batch['action'],torch.tensor([[-.4,.03]]*4)))
                np.testing.assert_array_equal(r.arrays['reward'],restored.arrays['reward'])

    def test_critic_calibration_freezes_actor_and_temperature(self):
        with settings(HIDDEN_DIM=16, BATCH_SIZE=4):
            agent=m.SAC(torch.device('cpu'))
            replay=m.UniformReplay(8)
            for i in range(8):
                replay.add([.1,.2,.3],[-.2,.5],-1.,[.1,.2,.31],False,False)
            before={k:v.clone() for k,v in agent.actor.state_dict().items()}
            alpha=agent.log_alpha.detach().clone()
            q={k:v.clone() for k,v in agent.q1.state_dict().items()}
            stats=agent.update(replay,critic_only=True)
            self.assertFalse(stats['actor_updated'])
            self.assertFalse(stats['alpha_updated'])
            self.assertTrue(torch.equal(alpha,agent.log_alpha))
            self.assertTrue(all(torch.equal(v,agent.actor.state_dict()[k]) for k,v in before.items()))
            self.assertTrue(any(not torch.equal(v,agent.q1.state_dict()[k]) for k,v in q.items()))
            self.assertTrue(agent.update(replay)['actor_updated'])

    def test_selection_uses_all_training_cycles_and_fixed_fallback(self):
        def candidate(step,irr,unmet,soc,score,qualified=False):
            return {'global_step':step,'summary':{'qualified':qualified,'irr_steps':irr,'demand_unmet_steps':unmet,
                    'soc_working_band_violation_integral_soc_s':soc,'joint_corrected_fuel_l_per_100km':score}}
        self.assertEqual(m.choose_checkpoint([candidate(1,1,0,0,1),candidate(2,0,0,0,4,True)])['global_step'],2)
        self.assertEqual(m.choose_checkpoint([candidate(1,0,1,0,1),candidate(2,0,0,1,4)])['global_step'],2)
        self.assertEqual(m.choose_checkpoint([candidate(2,0,0,0,1,True),candidate(1,0,0,0,1,True)])['global_step'],1)
        self.assertEqual(set(m.SELECTION_CYCLE_WEIGHTS),{'WLTC','CITY','MOUNTAIN','HIGHWAY'})

    def test_full_pipeline_and_interrupted_resume(self):
        # Tiny synthetic budget, actual plant, real SAC gradients and checkpoints.
        for replay_mode in ['uniform']:
            with self.subTest(replay=replay_mode), tempfile.TemporaryDirectory(dir=HERE) as d, settings(
                    HIDDEN_DIM=16,BATCH_SIZE=4,REPLAY_CAPACITY=32,STAGE_B_REPLAY_CAPACITY=32,
                    RANDOM_EXPLORATION_STEPS=8,LEARNING_STARTS=8,TOTAL_EPISODES=70,
                    SAVE_PLOTS=False,SEEDS=[0],REPLAY_MODE=replay_mode):
                root=Path(d);cycles=synthetic_cycles()
                params=m.run_parameters(torch.device('cpu'),cycles[0])
                params['training_protocol']=m.mixed_training_protocol(cycles)
                for folder in ['reference','resumed']:
                    out=root/folder
                    if folder=='reference':
                        with contextlib.redirect_stdout(io.StringIO()):
                            m.train_seed(0,out,cycles,torch.device('cpu'),params,False)
                    else:
                        original=m.atomic_torch_save
                        def interrupt(path,value):
                            original(path,value)
                            if path.name=='latest_training.pt' and value['episode']==47:
                                raise InterruptedError('synthetic interruption after saved episode 47')
                        with settings(atomic_torch_save=interrupt), contextlib.redirect_stdout(io.StringIO()):
                            with self.assertRaises(InterruptedError):
                                m.train_seed(0,out,cycles,torch.device('cpu'),params,False)
                        with contextlib.redirect_stdout(io.StringIO()):
                            m.train_seed(0,out,cycles,torch.device('cpu'),params,True)
                reference=m.load_checkpoint(root/'reference/seed_0/latest_training.pt',torch.device('cpu'))
                resumed=m.load_checkpoint(root/'resumed/seed_0/latest_training.pt',torch.device('cpu'))
                self.assertEqual(resumed['global_step'],280)
                self.assertEqual(resumed['stage'],'stage_b')
                self.assertEqual(resumed['mixed_training_state']['calibration_steps'],8)
                self.assertGreater(sum(resumed['mixed_training_state']['mixed_steps_by_cycle'].values()),0)
                for network in ['actor','q1','q2','target_q1','target_q2']:
                    for key,tensor in reference['agent'][network].items():
                        self.assertTrue(torch.equal(tensor,resumed['agent'][network][key]),(replay_mode,network,key))
                self.assertTrue(torch.equal(reference['agent']['log_alpha'],resumed['agent']['log_alpha']))
                seed_dir=root/'resumed/seed_0'
                rows=m.load_csv(seed_dir/'training_episodes.csv')
                self.assertEqual(sum(int(r['episode_interaction_steps']) for r in rows),280)
                self.assertEqual(len(rows),resumed['episode'])
                # Internal evaluation must preserve RNG, including construction of a fresh environment.
                agent=m.SAC(torch.device('cpu'));agent.load_state_dict(resumed['agent'])
                state=m.rng_state()
                with contextlib.redirect_stdout(io.StringIO()):
                    joint,_=m.evaluate_joint(agent,cycles,0,1,280,root/'rng_eval')
                np.testing.assert_array_equal(state['numpy'][1],m.rng_state()['numpy'][1])
                self.assertTrue(torch.equal(state['torch_cpu'],m.rng_state()['torch_cpu']))
                self.assertEqual(set(resumed['candidates'][-1]['cycle_summaries']),set(m.TRAIN_STEP_FRACTIONS))
                selections=m.prepare_best_model(seed_dir,torch.device('cpu'))
                with contextlib.redirect_stdout(io.StringIO()):
                    m.evaluate_best_wltc(seed_dir,selections,cycles[0],torch.device('cpu'))
                    m.evaluate_best_external(seed_dir,selections,cycles[1:],torch.device('cpu'))
                m.write_training_update_summary(seed_dir)
                update=json.loads((seed_dir/'training_update_summary.json').read_text(encoding='utf-8'))
                self.assertEqual(update['mixed_observed_steps_by_cycle'],resumed['mixed_training_state']['mixed_steps_by_cycle'])

    def test_main_suite_reports_all_five_seeds_and_separates_external_tests(self):
        cycles=synthetic_cycles()
        cycles += [replace(cycles[0],spec=m.CycleSpec(name,HERE/(name+'.synthetic')))
                   for name in ['NEDC','UDDS','HWFET','US06']]
        for c in cycles:
            c.metadata={**c.metadata,'source_sha256':'synthetic','processed_sha256':'synthetic'}
        report={'ok':True,'cycles':[c.metadata for c in cycles],'errors':[]}
        with tempfile.TemporaryDirectory(dir=HERE) as d, settings(
                HIDDEN_DIM=8,BATCH_SIZE=4,REPLAY_CAPACITY=32,STAGE_B_REPLAY_CAPACITY=32,
                RANDOM_EXPLORATION_STEPS=8,LEARNING_STARTS=8,TOTAL_EPISODES=51,SAVE_PLOTS=False), \
                patch.object(m,'load_dataset',return_value=(cycles,report)), \
                patch('sys.argv',['train_mix_ts_sac.py','--output-root',d,'--run-dir',str(Path(d)/'suite'),'--no-plots']), \
                contextlib.redirect_stdout(io.StringIO()):
            m.main()
            root=Path(d)/'suite'
            rows=m.load_csv(root/'Best_model_results.csv')
            self.assertEqual(len(rows),40)
            self.assertEqual(len(m.load_csv(root/'Best_external_test_results.csv')),20)
            self.assertEqual(len(m.load_csv(root/'Best_training_cycle_results.csv')),20)
            self.assertEqual(len(m.load_csv(root/'Best_joint_selection.csv')),5)
            summaries=m.load_csv(root/'Best_seed_summary.csv')
            self.assertEqual(len(summaries),8)
            self.assertTrue(all(r['complete']=='True' and r['seed_count']=='5' for r in summaries))
            self.assertTrue(json.loads((root/'suite_complete.json').read_text(encoding='utf-8'))['completed'])
            with patch('sys.argv',['train_mix_ts_sac.py','--output-root',d,'--run-dir',str(root),
                                   '--resume','--data-dir',str(m.DATA_DIRECTORY),'--no-plots']):
                m.main()
            self.assertEqual(len(m.load_csv(root/'Best_model_results.csv')),40)



if __name__=='__main__':
    unittest.main(verbosity=2)
