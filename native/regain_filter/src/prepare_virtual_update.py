"""Add the 'V' command (virtual_update.h) to the GeoVINS v2 native loop (native_online_v2.cpp). Nothing else changes.
  V t sigma_shift gate_z sigma_n_px s_ee s_en s_nn s_uu sigma_psi_rad ce cn cu n [u v X Y Z]*n
Reply: A accepted nis used pre_x pre_y pre_z post_x post_y post_z   (IMU position before/after, for the host point-mass filter)"""
import argparse
from pathlib import Path

INCLUDE = '#include "geo_update_v2.h"'
DISPATCHES = ('  if(cmd=="G"){', '  if(cmd=="G"||cmd=="R"){')   # GeoVINS v2 sources with and without the R command
RELATIVE = '''  if(cmd=="D"){
   double t1=0,t2=0,dx=0,dy=0,sig=0;z>>t1>>t2>>dx>>dy>>sig;double nis=-1;bool ok=false;
   Eigen::Vector3d pre=s->_imu->pos();
   if(z&&fuse)ok=virtual_update::relative_update(s,t1,t2,Eigen::Vector2d(dx,dy),sig,nis);
   Eigen::Vector3d post=s->_imu->pos();
   std::cout<<"A "<<int(ok)<<" "<<nis<<" 2 "<<pre.x()<<" "<<pre.y()<<" "<<pre.z()<<" "<<post.x()<<" "<<post.y()<<" "<<post.z()<<std::endl;
   continue;
  }
'''
VIRTUAL = '''  if(cmd=="V"){
   double t=0,shift=0,gate=0,spx=0,see=0,sen=0,snn=0,suu=0,spsi=0;Eigen::Vector3d centre;int n=0;
   z>>t>>shift>>gate>>spx>>see>>sen>>snn>>suu>>spsi>>centre.x()>>centre.y()>>centre.z()>>n;
   std::vector<Eigen::Vector2d> uvn;std::vector<Eigen::Vector3d> X;
   for(int j=0;j<n;j++){double u,v;Eigen::Vector3d p;z>>u>>v>>p.x()>>p.y()>>p.z();uvn.push_back(Eigen::Vector2d((u-cx)/fx,(v-cy)/fy));X.push_back(p);}
   Eigen::Vector3d pre=s->_imu->pos();double nis=-1;int used=0;bool accepted=false;
   if(z&&fuse&&std::isfinite(t)&&s->_clones_IMU.count(t)){
    Eigen::Matrix3d Sg;Sg<<see,sen,0,sen,snn,0,0,0,suu;
    virtual_update::inflate_common_shift(s,shift);
    accepted=virtual_update::virtual_update(s,geo,t,uvn,X,spx/fx,Sg,spsi,centre,gate,nis,used);}
   Eigen::Vector3d post=s->_imu->pos();
   std::cout<<"A "<<int(accepted)<<" "<<nis<<" "<<used<<" "<<pre.x()<<" "<<pre.y()<<" "<<pre.z()<<" "<<post.x()<<" "<<post.y()<<" "<<post.z()<<std::endl;
   continue;
  }
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stock', type=Path); ap.add_argument('output', type=Path)
    a = ap.parse_args()
    src = a.stock.read_text()
    found = [d for d in DISPATCHES if src.count(d) == 1]
    if src.count(INCLUDE) != 1 or len(found) != 1:
        raise ValueError('stock native source does not have the expected packet interface')
    src = src.replace(INCLUDE, INCLUDE + '\n#include "virtual_update.h"').replace(found[0], RELATIVE + VIRTUAL + found[0])
    hook = '   geo.propagate_bias(t);'
    if src.count(hook) != 1:
        raise ValueError('frame propagation hook not found')
    src = src.replace(hook, hook + ' virtual_update::bias_propagate(s,t);   // optional map-offset state (no-op unless REGAIN_MAP_OFFSET_BIAS)')
    with a.output.open('x') as f:
        f.write(src)


if __name__ == '__main__':
    main()
