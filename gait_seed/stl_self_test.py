"""Small deterministic tests for the independent STL audit."""
import unittest
from types import SimpleNamespace
import numpy as np
from stl_check import point_triangle,sphere
from stl_self import closest_pair,frame_faces,match_faces

class Distances(unittest.TestCase):
    def test_projection(self):
        T=np.array([[0.,0.,0.],[2.,0.,0.],[0.,2.,0.]])
        P=np.array([[.125,.5,.2],[1.3,1.3,.1],[-.5,-.5,.15],[2.,1.,1.]])
        d,Q=point_triangle(P,T)
        truth=np.array([[.125,.5,0.],[1.,1.,0.],[0.,0.,0.],[1.5,.5,0.]])
        np.testing.assert_allclose(Q,truth,atol=1.e-12)
        np.testing.assert_allclose(d,np.sum((P-truth)**2,axis=1))
        d,Q=point_triangle(P,np.zeros((3,3)))
        np.testing.assert_allclose(d,np.sum(P**2,axis=1))
    def test_engaged_edges(self):
        # Two perpendicular skew edges whose minimizers are both interior.
        A=np.array([[[-.4,0.,0.],[.5,0.,0.],[0.,0.,-.05]]])
        B=np.array([[[0.,-.3,.2],[0.,.7,.2],[0.,0.,.5]]])
        d,_,a,b=closest_pair(A,B)
        self.assertAlmostEqual(d,.2,12)
        np.testing.assert_allclose(a,[0.,0.,0.],atol=1.e-12)
        np.testing.assert_allclose(b,[0.,0.,.2],atol=1.e-12)
    def test_disjoint_support(self):
        rng=np.random.default_rng(7199)
        def mesh(z):
            v=rng.normal(0.,.08,size=(60,3))+[0.,0.,z]
            return SimpleNamespace(name='part',v=v,f=np.arange(60).reshape(-1,3),p=np.zeros((1,3)),
                                   R=np.eye(3)[None],world=lambda x,i:x)
        for _ in range(5):
            A=mesh(0.);B=mesh(1.)
            ids,jds=np.indices((20,20))
            d,*_=closest_pair(A.v[A.f[ids.ravel()]],B.v[B.f[jds.ravel()]])
            ia,ib=frame_faces(A,B,0,np.array([0.,0.,1.]),d+.003)
            cand,count=match_faces(A,B,0,ia,ib,d+.003)
            self.assertIsNotNone(cand)
            self.assertAlmostEqual(d,cand['clearance_m'],11)
            self.assertGreater(count,0)

    def test_global_sphere(self):
        # Brute-force equality against all frame/triangle pairs.
        rng=np.random.default_rng(2048)
        for i in range(8):
            v=rng.normal(size=(150,3))*rng.random()*.2
            f=np.arange(len(v)).reshape(-1,3)
            tri=v[f]
            mesh=SimpleNamespace(v=v,f=f,tri=tri,bid=0,name='synthetic')
            P=rng.normal(size=(100,3))*.1+np.array([0.,.8,0.])
            hist=SimpleNamespace(ball=P,to_local=lambda x,b:x,point=lambda x,b,i:x)
            record=sphere(mesh,hist,.23)
            D,_=point_triangle(P[:,None,:],tri[None,:,:,:])
            distance=np.sqrt(D.min())-.23
            self.assertAlmostEqual(record['clearance_m'],distance,12)
            actual=np.linalg.norm(np.array(record['point_a_m'])-np.array(record['point_b_m']))
            self.assertAlmostEqual(actual,abs(distance),12)

if __name__=='__main__':
    unittest.main()
