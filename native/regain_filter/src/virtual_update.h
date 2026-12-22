#pragma once
// One correlation registration of a keyframe against the map, applied as n virtual 2D-3D points of the capture clone.
// All points of one packet share one map registration error e (3-D, covariance Sigma) and one heading error psi about the
// packet centre (sigma_psi); each point also has independent pixel noise sigma_n (normalised units):
//   z_i = pi(T_clone, X_i + e + psi x (X_i - c)) + n_i  ->  R = J Sigma J^T + J_psi J_psi^T sigma_psi^2 + sigma_n^2 I
// so the packet carries the information of one registration, not of n independent points. Gating is done by the host
// (point-mass filter); gate_z > 0 adds a chi-square gate here (Wilson-Hilferty quantile of 2n degrees of freedom).
// Optional common-shift inflation (sigma_shift > 0, before the update): sigma_shift^2 added to every horizontal position of the
// sliding window (IMU, clones, SLAM features) as one shared offset, i.e. "the whole local trajectory may be shifted".
#include <cmath>
#include <vector>
#include "types/Vec.h"
#include <cstdlib>
#include <string>
#include <sstream>
namespace virtual_update {
// [v2c] Optional horizontal map-offset state b (REGAIN_MAP_OFFSET_BIAS="sigma_b,length_m"): a first-order Gauss-Markov process over the
// distance flown (stationary sigma_b, correlation length length_m), shared by all V packets: z_i = pi(T, X_i + [b;0] + e + ...).
// Slowly varying offsets between the map and the world go into b instead of the vehicle velocity. Off when unset.
struct Bias{std::shared_ptr<ov_type::Vec> b;double sigma=0,length=0,last=-1;bool tried=false;};
inline Bias& bias(){static Bias x;return x;}
inline void bias_setup(const std::shared_ptr<ov_msckf::State>& s){
 Bias& B=bias();if(B.tried)return;B.tried=true;const char* e=std::getenv("REGAIN_MAP_OFFSET_BIAS");if(!e||!*e)return;
 std::string v=e;for(auto& ch:v)if(ch==',')ch=' ';std::istringstream z(v);z>>B.sigma>>B.length;if(!z||!(B.sigma>0))return;
 B.b=std::make_shared<ov_type::Vec>(2);B.b->set_value(Eigen::Vector2d::Zero());B.b->set_fej(Eigen::Vector2d::Zero());
 ov_msckf::StateHelper::initialize_invertible(s,B.b,{s->_imu},Eigen::MatrixXd::Zero(2,15),Eigen::MatrixXd::Identity(2,2),
  Eigen::MatrixXd::Identity(2,2)*B.sigma*B.sigma,Eigen::VectorXd::Zero(2));
}
inline void bias_propagate(const std::shared_ptr<ov_msckf::State>& s,double t){
 Bias& B=bias();if(!B.b)return;if(B.last<0){B.last=t;return;}double dt=t-B.last;B.last=t;if(!(dt>0)||!(B.length>0))return;
 double phi=std::exp(-s->_imu->vel().head<2>().norm()*dt/B.length);
 Eigen::MatrixXd Phi=Eigen::MatrixXd::Identity(2,2)*phi,Q=Eigen::MatrixXd::Identity(2,2)*B.sigma*B.sigma*(1-phi*phi);
 ov_msckf::StateHelper::EKFPropagation(s,{B.b},{B.b},Phi,Q);Eigen::Vector2d v=B.b->value()*phi;B.b->set_value(v);B.b->set_fej(v);
}
inline double chi2_quantile(int dof, double z){double k=dof,a=2.0/(9.0*k),c=1-a+z*std::sqrt(a);return k*c*c*c;}

inline void inflate_common_shift(const std::shared_ptr<ov_msckf::State>& s,double sigma){
 if(!(sigma>0))return;
 std::vector<std::shared_ptr<ov_type::Type>> order;order.push_back(s->_imu->p());
 for(auto& c:s->_clones_IMU)order.push_back(c.second->p());
 for(auto& f:s->_features_SLAM)if(f.second->size()==3)order.push_back(f.second);
 Eigen::MatrixXd P=ov_msckf::StateHelper::get_marginal_covariance(s,order);
 const int n=order.size();
 for(int axis=0;axis<2;axis++)for(int a=0;a<n;a++)for(int b=0;b<n;b++)P(3*a+axis,3*b+axis)+=sigma*sigma;
 ov_msckf::StateHelper::set_initial_covariance(s,P,order);
}

// [v2e] Relative horizontal displacement of the IMU between two clones (frame-to-frame ground correlation):
// z = p(t2) - p(t1) (horizontal) + n, n ~ N(0, sigma^2 I); chi-square gate (2 dof, 99.9 %).
inline bool relative_update(const std::shared_ptr<ov_msckf::State>& s,double t1,double t2,const Eigen::Vector2d& d,double sigma,double& nis){
 nis=-1;if(!s->_clones_IMU.count(t1)||!s->_clones_IMU.count(t2)||!(sigma>0)||t1==t2)return false;
 auto c1=s->_clones_IMU.at(t1),c2=s->_clones_IMU.at(t2);std::vector<std::shared_ptr<ov_type::Type>> order{c1,c2};
 Eigen::MatrixXd H=Eigen::MatrixXd::Zero(2,12);H.block<2,2>(0,3)=-Eigen::Matrix2d::Identity();H.block<2,2>(0,9)=Eigen::Matrix2d::Identity();
 Eigen::Vector2d r=d-(c2->pos()-c1->pos()).head<2>();Eigen::MatrixXd R=Eigen::MatrixXd::Identity(2,2)*sigma*sigma;
 Eigen::MatrixXd P=ov_msckf::StateHelper::get_marginal_covariance(s,order);Eigen::Matrix2d S=H*P*H.transpose()+R;
 nis=r.dot(S.ldlt().solve(r));if(!std::isfinite(nis)||nis>13.815510558)return false;
 ov_msckf::StateHelper::EKFUpdate(s,order,H,r,R);return true;
}

inline bool virtual_update(const std::shared_ptr<ov_msckf::State>& s,h23::GeoUpdaterV2& geo,double t,const std::vector<Eigen::Vector2d>& uvn,
  const std::vector<Eigen::Vector3d>& X,double sigma_n,const Eigen::Matrix3d& Sigma,double sigma_psi,const Eigen::Vector3d& centre,double gate_z,
  double& nis,int& used){
 nis=-1;used=0;auto it=s->_clones_IMU.find(t);if(it==s->_clones_IMU.end())return false;
 std::vector<int> ok;for(int i=0;i<(int)X.size();i++)if(geo.depth_valid(t,X[i],false)&&geo.depth_valid(t,X[i],s->_options.do_fej))ok.push_back(i);
 if(ok.size()<3)return false;
 const int m=ok.size();Eigen::MatrixXd H(2*m,6),J(2*m,3),Jp(2*m,1);Eigen::VectorXd r(2*m);bias_setup(s);
 for(int k=0;k<m;k++){int i=ok[k];Eigen::Vector3d Xi=X[i];if(bias().b){Xi.head<2>()+=bias().b->value();}
  Eigen::MatrixXd Hc;Eigen::Matrix<double,2,3> Hf;geo.linearize(t,Xi,Hc,Hf);Eigen::Vector2d pred=geo.project(t,Xi);
  H.block(2*k,0,2,6)=Hc;J.block(2*k,0,2,3)=Hf;r.segment(2*k,2)=uvn[i]-pred;Eigen::Vector3d d(-(X[i].y()-centre.y()),X[i].x()-centre.x(),0.);Jp.block(2*k,0,2,1)=Hf*d;}
 Eigen::MatrixXd R=J*Sigma*J.transpose()+Jp*Jp.transpose()*(sigma_psi*sigma_psi)+Eigen::MatrixXd::Identity(2*m,2*m)*(sigma_n*sigma_n);
 std::vector<std::shared_ptr<ov_type::Type>> order{it->second};
 if(bias().b){order.push_back(bias().b);Eigen::MatrixXd Hb(2*m,8);Hb.leftCols(6)=H;Hb.rightCols(2)=J.leftCols(2);H=Hb;}
 Eigen::MatrixXd P=ov_msckf::StateHelper::get_marginal_covariance(s,order);Eigen::MatrixXd S=H*P*H.transpose()+R;
 Eigen::LDLT<Eigen::MatrixXd> ldlt(S);if(ldlt.info()!=Eigen::Success)return false;
 nis=r.dot(ldlt.solve(r));used=m;if(!std::isfinite(nis))return false;
 if(gate_z>0&&nis>chi2_quantile(2*m,gate_z))return false;
 ov_msckf::StateHelper::EKFUpdate(s,order,H,r,R);return true;
}
}
