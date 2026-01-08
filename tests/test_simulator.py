import numpy as np
from studytime_blotto import Simulator, TopicParams, greedy_policy

def test_step_and_rollout():
    params = [TopicParams(0.1, 1.0, 0.02, 1.5),
              TopicParams(0.2, 1.2, 0.03, 1.2)]
    sim = Simulator(params, noise=0.0, seed=0)
    alloc = [0,1,0,1,0]
    score = sim.rollout(alloc)
    assert 0 < score <= 2.0

def test_greedy_policy_length():
    params = [TopicParams(0.1, 1.0, 0.02, 1.5),
              TopicParams(0.2, 1.2, 0.03, 1.2),
              TopicParams(0.0, 1.5, 0.01, 2.0)]
    sim = Simulator(params, noise=0.0, seed=0)
    alloc = greedy_policy(sim, budget=20)
    assert len(alloc) == 20
