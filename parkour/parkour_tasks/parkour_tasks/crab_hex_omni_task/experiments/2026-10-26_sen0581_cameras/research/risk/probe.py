import numpy as np, sys, glob, json, os
d=sys.argv[1]
fs=sorted(glob.glob(d+'/raw/*.npz')); print(len(fs))
z=np.load(fs[0])
q=z['root_quat_w'][0]; print('quat0',q)
def rotmat(q):
    w,x,y,zz=q
    return np.array([[1-2*(y*y+zz*zz),2*(x*y-w*zz),2*(x*zz+w*y)],[2*(x*y+w*zz),1-2*(x*x+zz*zz),2*(y*zz-w*x)],[2*(x*zz-w*y),2*(y*zz+w*x),1-2*(x*x+y*y)]])
R=rotmat(q); r=z['root_pos_w'][0]
names=json.load(open(d+'/run_meta.json'))['body_names']
for i,n in enumerate(names):
    if n.endswith('Hip') or n=='body' or n.endswith('Footpad'):
        print(n, np.round(R.T@(z['body_pos_w'][0,i]-r),3))
print('root z',r, 'terrain_z0',z['terrain_z'][0], 'foot z',z['foot_pos_w'][0,:,2])
print('done idx',np.where(z['done'])[0][:10], 'fail idx',np.where(z['crab_failure'])[0][:10], 'len',len(z['done']))
print('seg ids',np.unique(z['segment_id']))
print('lin vel b during fwd-ish', z['root_lin_vel_b'][600:2000:200], z['cmd_applied'][600:2000:200])
print('leg_contact_force max', z['leg_contact_force'].max(0))
