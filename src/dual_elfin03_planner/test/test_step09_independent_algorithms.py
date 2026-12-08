# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function
import unittest
import numpy as np
from dual_elfin03_planner.config_node import ConfigNode
from dual_elfin03_planner.rrt_safe_cubic_bspline import rrt_safe_cubic_bspline
from dual_elfin03_planner.rrt_bspline_smooth import rrt_bspline_smooth
from dual_elfin03_planner.rrt_planning_budgeted import _repairs, rrt_planning_budgeted
from dual_elfin03_planner.rrt_planning_portfolio import rrt_planning_portfolio
from dual_elfin03_planner.resample_toppra_for_control import resample_toppra_for_control

class AlgorithmsTest(unittest.TestCase):
    def obstacle(self,n=2):
        o=ConfigNode.from_mapping({"nq":n,"qMin":-np.ones(n),"qMax":np.ones(n),"Weight":np.ones(n),"weight":np.ones(n),"stepSize":.2,"goalBias":.1,
            "maxJointStep":.1,"validationStep":.1,"maxEdgeSamples":1000,"zeroDistanceTolerance":1e-14,"zeroEdgeTolerance":1e-14,"dynamicDomain":{"enabled":False},"bridgeTest":{"enabled":False}})
        o.stateValidityCallback=lambda q:(bool(np.all(np.abs(q)<=1.0)),ConfigNode.from_mapping({"reason":"valid" if np.all(np.abs(q)<=1.0) else "joint_limit_violation"}))
        return o
    def test_safe_spline(self):
        p=np.array([[0.,0.],[.4,.2],[.8,0.]])
        s,m,r=rrt_safe_cubic_bspline(p,30);self.assertTrue(r.valid);self.assertTrue(np.allclose(s[0],p[0]));self.assertTrue(np.allclose(s[-1],p[-1]))
    def test_global_bspline(self):
        o=self.obstacle();p=np.array([[0.,0.],[.2,.1],[.4,.2]])
        s,m,r=rrt_bspline_smooth(p,o,40,3,.15,2.0,{"maximumLengthRatio":1.2,"nonlocalRepeatTolerance":.001});self.assertEqual(m.degree,3);self.assertTrue(r.endpointValid)
    def test_budgeted_direct(self):
        o=self.obstacle();opt=ConfigNode.from_mapping({"maxPlanningTime":1.,"randomSeed":1,"storeTrees":True,"printSummary":False})
        status,path,info=rrt_planning_budgeted(np.zeros(2),np.array([.2,.1]),o,100,opt);self.assertTrue(status);self.assertEqual(path.shape,(2,2));self.assertEqual(info.connectedGoalCandidatePythonIndex,0)
    def test_invalid_start_retraction_seed_does_not_abort_search(self):
        o=self.obstacle()
        o.stateValidityCallback=lambda q:(
            bool(np.asarray(q)[0] <= .5),
            ConfigNode.from_mapping({"reason":"valid" if np.asarray(q)[0] <= .5 else "environment_collision"}))
        opt=ConfigNode.from_mapping({"maxPlanningTime":1.,"randomSeed":1,"storeTrees":True,"printSummary":False,
                                     "startRetractionOffsets":[[.8,0.]]})
        status,path,info=rrt_planning_budgeted(np.zeros(2),np.array([.2,.1]),o,100,opt)
        self.assertTrue(status)
        self.assertEqual(info.startRetractionNodes,0)
        # MATLAB seedStartRetractionChain只把边检查数汇总到report；
        # 脱困种子失败不进入主搜索的edgeFailureCounts。
        self.assertEqual(info.edgeFailureCounts.environmentCollision,0)
    def test_boundary_repair_uses_edge_origin_when_last_valid_is_empty(self):
        o=self.obstacle()
        opt=ConfigNode.from_mapping({"repairsPerFailure":2,"repairRadius":.08,
                                     "minimumPartialProgress":.004,"duplicateNodeTolerance":1e-8,
                                     "repairQueueLimit":32})
        detail=ConfigNode.from_mapping({"failedConfiguration":[.6,0.],
                                        "lastValidConfiguration":[]})
        queue=_repairs([],np.zeros(2),detail,o,opt)
        self.assertEqual(len(queue),2)
        self.assertTrue(all(np.asarray(item).shape==(2,) for item in queue))
    def test_portfolio_serial(self):
        o=self.obstacle();opt=ConfigNode.from_mapping({"maxPlanningTime":1.,"randomSeed":1,"storeTrees":True,"printSummary":False,"portfolioWorkerCount":2,"useParallelPortfolio":False,"portfolioSeedStride":100,"portfolioFusionTime":.1,"portfolioFusionCandidateCount":10})
        status,path,info=rrt_planning_portfolio(np.zeros(2),np.array([.2,.1]),o,100,opt);self.assertTrue(status);self.assertFalse(info.portfolioParallelUsed)
    def test_resample(self):
        cfg=ConfigNode.from_mapping({"nq":2,"controlPeriod":.1,"qPlanMin":[-1,-1],"qPlanMax":[1,1],"qdPlanMax":[2,2],"qddSoftMax":[10,10],"jointNames":["j1","j2"]})
        t=np.array([0.,.2]);q=np.array([[0.,0.],[.2,.1]]);dq=np.zeros_like(q);ddq=np.zeros_like(q)
        c,r,s=resample_toppra_for_control(ConfigNode.from_mapping({"time":t,"position":q,"velocity":dq,"acceleration":ddq}),cfg,None,{"saveOutput":False,"checkCollision":False,"failOnInvalid":False,"printSummary":False})
        self.assertEqual(c.q.shape,(3,2));self.assertTrue(c.isUniformTime)
if __name__=='__main__':unittest.main()
