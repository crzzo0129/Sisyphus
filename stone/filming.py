"""Offscreen rendering of the unedited simulated poses with a gravity-level lens."""
import argparse, math, json, time, os, subprocess
from pathlib import Path
import numpy as np
import mujoco as mj
import moderngl as gl
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

BASE=Path(__file__).resolve().parent
DARK=(.032,.045,.067)
ONYX=(.017,.025,.039)
PALE=(.709,.775,.8)
TEAL=(.017,.421,.405)
AMBER=(.87,.324,.048)
SIDE=(.158,.173,.176)

def unit(x):
    return x/np.linalg.norm(x)
def tr(p,R=None):
    M=np.eye(4)
    M[:3,3]=p
    if R is not None:M[:3,:3]=R
    return M
def view(eye,center,up):
    front=unit(center-eye)
    right=unit(np.cross(front,up))
    top=np.cross(right,front)
    axes=np.stack([right,top,-front])
    return tr(-axes@eye,axes)
def perspective(ar,fovy,zmin=.01,zmax=240.):
    c=1./math.tan(math.radians(fovy*.5))
    k=zmin-zmax
    return np.array([[c/ar,0,0,0],[0,c,0,0],[0,0,(zmax+zmin)/k,2.*zmax*zmin/k],[0,0,-1.,0]])
def ortho(dim,zmin=.01,zmax=18.):
    return np.array([[1/dim,0,0,0],[0,1/dim,0,0],[0,0,2/(zmin-zmax),(zmax+zmin)/(zmin-zmax)],[0,0,0,1.]])
def gpu(A):
    return np.ascontiguousarray(A.T,dtype='f4').tobytes()
def geom_from_mesh(m,i):
    va,fa,na=m.mesh_vertadr[i],m.mesh_faceadr[i],m.mesh_normaladr[i]
    nv,nf,nn=m.mesh_vertnum[i],m.mesh_facenum[i],m.mesh_normalnum[i]
    # Faces and face normal indices are local to each mesh.
    vi=m.mesh_face[fa:fa+nf].ravel()
    ni=m.mesh_facenormal[fa:fa+nf].ravel()
    p=m.mesh_vert[va:va+nv][vi]
    n=m.mesh_normal[na:na+nn][ni]
    return np.column_stack([p,n])
def quad(a,b,c,d):
    n=unit(np.cross(b-a,c-a))
    return np.column_stack([(a,b,c,a,c,d),np.tile(n,(6,1))])
def box(h):
    pts=np.array([[i,j,k] for i in [-1,1] for j in [-1,1] for k in [-1,1]])*h
    return np.vstack([quad(*pts[ix]) for ix in
        ([0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3])])
def circ(r,H=0,N=24):
    a,b=np.meshgrid(np.linspace(0,2*math.pi,2*N+1),np.linspace(-math.pi*.5,math.pi*.5,2 if H else N+1))
    c=np.ones_like(a) if H else np.cos(b)
    n=np.stack((c*np.cos(a),c*np.sin(a),np.zeros_like(a) if H else np.sin(b)),axis=-1)
    p=r*n
    if H:p[:,:,2]=np.sign(b)*H
    v=np.concatenate([p,n],axis=-1)
    a1,b1,c1,d1=v[:-1,:-1],v[:-1,1:],v[1:,1:],v[1:,:-1]
    out=np.stack([a1,b1,c1,a1,c1,d1],axis=2).reshape(-1,6)
    if H:
        for j,k in [(0,-1),(1,1)]:
            ring=p[j]
            center=np.tile([0.,0.,k*H],(len(ring)-1,1))
            xyz=np.stack([center,ring[:-1],ring[1:]],axis=1).reshape(-1,3)
            out=np.vstack((out,np.c_[xyz,np.tile([0,0,k],(len(xyz),1))]))
    return out

VS="""#version 330 core
uniform mat4 model, vp;
in vec3 vert, normal;
out vec3 p,n,local;
void main(){
    p=(model*vec4(vert,1.)).xyz;
    n=mat3(model)*normal;
    local=vert;
    gl_Position=vp*vec4(p,1.);
}
"""
VDEPTH="""#version 330 core
uniform mat4 model, vp;
in vec3 vert;
void main(){ gl_Position=vp*model*vec4(vert,1.); }
"""
VSKY="""#version 330 core
out vec2 st;
void main(){
   st=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);
   gl_Position=vec4(st,1.,1.);
}
"""

class Stage:
    def __init__(self,m,deg,w=1280,h=720,samples=4,shadow=3072,profile=None,dusk=False):
        self.profile=profile
        self.w,self.h=w,h
        self.m=m
        self.d=mj.MjData(m)
        a=math.radians(deg)
        c,s=math.cos(a),math.sin(a)
        self.world=R=np.array([[c,0.,-s],[0,1,0],[s,0,c]])
        self.up=R[2]
        self.light_dir=unit(np.array([.015,.98,.152] if dusk else [-.84,-.315,.99]))
        self.light=R.T@self.light_dir
        backend=os.environ.get('STONE_GL_BACKEND')
        ctx=self.ctx=gl.create_standalone_context(require=330,**({'backend':backend} if backend else {}))
        print('renderer:',ctx.info['GL_RENDERER'],flush=True)
        self.main=prog=ctx.program(vertex_shader=VS,fragment_shader=(BASE/'surface.glsl').read_text())
        self.dep=ctx.program(vertex_shader=VDEPTH,fragment_shader='#version 330 core\nvoid main(){}')
        self.atmo=sky=ctx.program(vertex_shader=VSKY,fragment_shader=(BASE/'terrain.glsl').read_text())
        self.vaosky=ctx.vertex_array(sky,[])
        from .ridge import Ridge
        self.ridge=Ridge(ctx)
        for shader in (self.ridge.prog,sky,prog):shader['dusk'].value=int(dusk)
        self.depth=ctx.depth_texture((shadow,shadow))
        self.depth.repeat_x=self.depth.repeat_y=False
        self.depth.compare_func='<='
        self.depth.filter=(gl.LINEAR,gl.LINEAR)
        self.shadow=ctx.framebuffer(depth_attachment=self.depth)
        self.image=ctx.simple_framebuffer((w,h),components=4,samples=samples)
        self.resolve=ctx.simple_framebuffer((w,h),components=4)
        rng=np.random.default_rng(30972)
        a=rng.integers(0,256,size=(96,96,96),dtype=np.uint8)
        self.texture=ctx.texture3d((96,96,96),1,a.tobytes())
        self.texture.build_mipmaps()
        self.texture.filter=(gl.LINEAR_MIPMAP_LINEAR,gl.LINEAR)
        self.texture.use(1)
        prog['uShadow'].value=0
        prog['grain'].value=1
        prog['light'].value=tuple(self.light)
        prog['up'].value=tuple(self.up)
        sky['sun'].value=tuple(self.light_dir)
        sky['grain'].value=1
        self.objects=[]
        self.parts=[]
        def add(vtx,mode=0,col=PALE,idx=None,pos=None):
            buf=ctx.buffer(np.ascontiguousarray(vtx,dtype='f4').tobytes())
            vao=ctx.vertex_array(prog,[(buf,'3f 3f','vert','normal')])
            dv=ctx.vertex_array(self.dep,[(buf,'3f 12x','vert')])
            self.parts.append((vao,dv,mode,col,idx,tr(pos) if pos is not None else None))
        for j in range(m.ngeom):
            name=m.geom(j).name
            typ=m.geom_type[j]
            sz=m.geom_size[j]
            if typ==mj.mjtGeom.mjGEOM_MESH:
                i=m.geom_dataid[j]
                n=m.mesh(i).name
                # Draw the profiled road below once, including the summit.
                # A second untextured collision mesh used to obscure its surface.
                if n=='summit_hull' and profile is not None and m.geom_bodyid[j]==0:continue
                dark=any(k in n for k in ('pelvis','hip_pitch','waist_yaw','waist_roll','head_link','ankle_roll','wrist_pitch','wrist_roll','logo'))
                if 'contour' in n: dark=False
                col=ONYX if dark else PALE
                if 'logo' in n: col=AMBER
                if 'ankle_pitch' in n: col=DARK
                add(geom_from_mesh(m,i),4 if dark else 0,col,j)
            elif name in ('stone','ball'):
                self.gball=j
                self.R=float(sz[0])
                prog['radius'].value=self.R
                add(circ(self.R,N=122),1,PALE,j)
            elif name in ('left_guard','right_guard') and typ==mj.mjtGeom.mjGEOM_SPHERE:
                add(circ(sz[0],N=40),5,TEAL,j)
            elif name in ('chest_pad','back_guard'):
                radius,half=sz[:2]
                panel=circ(radius,half)
                left=circ(radius,N=32)
                right=left.copy()
                left[:,2]-=half
                right[:,2]+=half
                add(np.vstack([panel,left,right]),5,TEAL,j)
            elif '_pad_' in name:
                if typ==mj.mjtGeom.mjGEOM_BOX:
                    add(box(sz),5,TEAL,j)
                else:
                    add(circ(sz[0],N=16),5,TEAL,j)
            elif name.endswith(('_bracket','_mount','_stem','_palm')):
                add(box(sz),5,TEAL if name.endswith('_palm') else DARK,j)
            elif typ==mj.mjtGeom.mjGEOM_CYLINDER and m.geom_group[j]==2:
                add(circ(sz[0],sz[1]),4,DARK,j)
        # Everything below is outside the simulated working region.
        verts=profile.vertices.copy() if profile is not None else np.array([[-24.,0.,0.],[48.,0.,0.]])
        verts[0]-=24.*unit(verts[1]-verts[0])
        verts[-1]+=24.*unit(verts[-1]-verts[-2])
        def boards(y,width,z,h):
            pieces=[]
            for a,b in zip(verts[:-1],verts[1:]):
                v=box((.5*(b[0]-a[0]),width,h))
                v[:,0]+=.5*(a[0]+b[0])
                v[:,1]+=y
                v[:,2]+=a[2]+z+(v[:,0]-a[0])*(b[2]-a[2])/(b[0]-a[0])
                N=unit(np.array([a[2]-b[2],0,b[0]-a[0]]))
                v[v[:,5]>.95,3:]=N
                v[v[:,5]<-.95,3:]=-N
                pieces.append(v)
            return np.vstack(pieces)
        add(boards(0.,1.35,-.080,.080),2,SIDE,pos=(0.,0.,0.))
        add(boards(0.,1.347,-.21,.105),3,SIDE,pos=(0.,0.,0.))
        add(boards(0.,1.335,-.335,.028),4,DARK,pos=(0.,0.,0.))
        for y in (-1,1):
            add(boards(y*1.345,.015,-.075,.014),3,AMBER,pos=(0.,0.,0.))
            add(boards(y*1.344,.012,-.174,.012),4,DARK,pos=(0.,0.,0.))
        for x in range(-8,26,2):
            z=float(np.interp(x,verts[:,0],verts[:,2]))
            add(box((.095,.023,.096)),4,DARK,pos=(x,1.30,z-.005))
            add(box((.092,.024,.019)),3,AMBER,pos=(x,1.30,z+.071))
        self.feet=[m.geom(side+'_foot').id for side in ('left','right')]
        self.wrists=[m.body(side+'_wrist_yaw_link').id for side in ('left','right')]

    def camera(self,center,dist,az,el,fovy):
        # azimuth and elevation are in an inertial, gravity-aligned world frame.
        a,b=map(math.radians,[az,el])
        offset=self.world.T@np.array([math.sin(a)*math.cos(b),-math.cos(a)*math.cos(b),math.sin(b)])
        eye=center+dist*offset
        self.eye=eye
        M=view(eye,center,self.up)
        q=math.tan(math.radians(fovy/2.))
        cam=self.world@M[:3,:3].T@np.diag([1.,1.,-1.])
        self.atmo['camera'].write(gpu(cam))
        self.atmo['fov'].value=(q*(self.w/self.h),q)
        self.main['eye'].value=tuple(eye)
        return perspective(self.w/self.h,fovy)@M

    def draw(self,q,camera):
        d=self.d
        d.qpos[:]=q
        # Geoms, including meshes with asset transforms, must use these exact poses.
        mj.mj_fwdPosition(self.m,d)
        m=self.m
        ctx=self.ctx
        prog,dp=self.main,self.dep
        vp=self.camera(*camera)
        ball=d.geom_xpos[self.gball]
        prog['ball'].value=tuple(ball)
        prof=self.profile
        prog['baseZ'].value=0. if prof is None else float(np.interp(ball[0]-.64,prof.vertices[:,0],prof.vertices[:,2]))
        for k,side in enumerate('AB'):
            prog['sole'+side].value=tuple(d.geom_xpos[self.feet[k]])
            j=self.wrists[k]
            prog['palm'+side].value=tuple(d.xpos[j]+.105*d.xmat[j].reshape(3,3)[:,0])
        foc=ball.copy()
        foc[0]-=.53
        f=ortho(2.45)@view(foc+7.*self.light,foc,self.up)
        ctx.enable_only(gl.DEPTH_TEST)
        self.shadow.use()
        self.shadow.clear(depth=1.)
        dp['vp'].write(gpu(f))
        objects=[]
        for vao,dv,mode,col,g,M in self.parts:
            if g is not None: M=tr(d.geom_xpos[g],d.geom_xmat[g].reshape(3,3))
            A=gpu(M)
            if mode!=2:
                dp['model'].write(A)
                dv.render()
            objects.append((vao,A,mode,col))
        self.image.use()
        self.image.clear(.57,.63,.71,1.,depth=1.)
        self.depth.use(0)
        ctx.disable(gl.DEPTH_TEST)
        self.vaosky.render(vertices=3)
        ctx.enable(gl.DEPTH_TEST)
        self.ridge.render(vp@tr([0.,0.,0.],self.world.T),self.world@self.eye)
        prog['vp'].write(gpu(vp))
        prog['lightVP'].write(gpu(f))
        for vao,A,mode,col in objects:
            prog['albedo'].value=col
            prog['mode'].value=mode
            prog['model'].write(A)
            vao.render()
        ctx.copy_framebuffer(self.resolve,self.image)
        rgba=self.resolve.read(components=4,alignment=1)
        return Image.frombytes('RGB',(self.w,self.h),rgba,'raw','RGBX',0,-1)
