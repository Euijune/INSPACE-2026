#include <boost/math/distributions/chi_squared.hpp>
#include "feat/Feature.h"
#include "update/UpdaterHelper.h"
// GeoVINS V2 (H23) GeoSLAM landmark updater: independent extension to official OpenVINS. GPL-3.0-or-later.
//
// Changes from the V1 updater (third_party/h17_runtime/geovins/geo_update.h), plan GEOVINS_UPDATE_PLAN.ko.md 3절:
//  갱신 결정 1  delayed initialisation from >= min_obs keyframe observations (bearings + geographic positions)
//  갱신 결정 2  every re-match of a landmark adds a geographic position measurement (paper Eq. 40-1)
//  갱신 결정 3  landmark IDs are SuperPoint keyframe-track IDs (assigned by the matcher)
//  갱신 결정 4  no reuse ban: a retired ID that reappears is treated as a new track
//  갱신 결정 5  chi-square 95 % x 1 gates: bearing 5.991 (2 dof), position 7.815 (3 dof), init via StateHelper (95 % x 1)
//  갱신 결정 6  OpenVINS-style management: insert only while below the cap, retire on lost track or update_fail_count > 1
//  갱신 결정 7  camera-behind (cheirality) checks kept
// 2026-11-07 (plan 14절): the state's _features_SLAM map is shared with the general (KLT) SLAM features, so this updater
// keeps its own set of GeoSLAM IDs; the cap, the lost/failed retirement and is_landmark() only look at that set.
// [H27-2, 2026-11-16] Optional map-bias state (enable_bias; off = GeoVINS V3 as flown). V3 models the error of a geographic
// position measurement as white noise, independent between landmarks and between re-matches: z = p_f + n_g. With the bias the
// model is z = p_f + b + n_g, where b (3-D, map ENU) is the part of the map error that all measurements of one keyframe share:
// a first-order Gauss-Markov process over travelled distance with stationary covariance diag(sigma_h^2, sigma_h^2, sigma_u^2)
// and correlation length L (length <= 0: constant). b is an ordinary filter state (ov_type::Vec), so the filter keeps its
// correlation with the vehicle and landmark positions; it cannot be observed on its own, which is what bounds the absolute
// position variance from below by the map error. Design: H27-2 PLAN.ko.md 3절.
#pragma once
#include "state/State.h"
#include "state/StateHelper.h"
#include "utils/quat_ops.h"
#include <deque>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>
#include <cmath>
#include <Eigen/Eigenvalues>
#include "types/Vec.h"
namespace h23 {
inline std::shared_ptr<ov_msckf::State> make_state(){
 ov_msckf::StateOptions o;o.num_cameras=1;o.do_fej=true;
 o.do_calib_camera_pose=false;o.do_calib_camera_intrinsics=false;o.do_calib_camera_timeoffset=false;
 auto s=std::make_shared<ov_msckf::State>(o);
 ov_msckf::StateHelper::set_initial_covariance(s,Eigen::MatrixXd::Identity(15,15)*.1,{s->_imu});return s;
}
struct GeoStats{int initialized=0,init_rejected=0,init_waiting_cap=0,bearing_ok=0,bearing_rejected=0,position_ok=0,position_rejected=0,
 retired_lost=0,retired_failed=0,pending_dropped=0,depth_rejected=0;};
class GeoUpdaterV2 {
 std::shared_ptr<ov_msckf::State> s;size_t nc,ng,cap,min_obs;double bearing_gate,position_gate;
 std::deque<double> recent,geographic_frames;
 struct Obs{double stamp;Eigen::Vector2d uv;bool has_map;Eigen::Vector3d map;};
 std::map<size_t,std::vector<Obs>> pending;
 std::map<size_t,double> failed_through;
 std::set<size_t> abandoned;
 std::map<size_t,int> fail_count;std::map<size_t,double> last_seen;
 std::set<std::pair<size_t,double>> bearings_used;
 std::set<size_t> geo_ids;   // GeoSLAM landmarks in s->_features_SLAM (bootstrap + delayed initialisations)
 std::shared_ptr<ov_type::Vec> bias;Eigen::Matrix3d bias_cov=Eigen::Matrix3d::Zero();double bias_length=0,bias_last=-1;   // [H27-2]
 public:
 GeoStats stats;
 // A read-only individual row preflight. It never inserts into pending,
 // consumes a bearing, changes covariance, or allocates a native ID.
 std::set<std::pair<size_t,double>> h48_used_sp;
 struct H48Row {
  int live=0, existing=0, prior=0, have_stamp=0, bearing_reused=0, sp_reused=0;
  int support=0, usable=0, maps=0, depth_fail=0, stage=0, pass=0;
  double nis=-1, threshold=-1, influence=-1, ie=0.,in=0.,inn=0.;
 };
 void h48_sp_visit(const std::vector<std::shared_ptr<ov_core::Feature>>& accepted){
  for(const auto& f:accepted) for(double ts:f->timestamps[0]) h48_used_sp.insert({f->featid,ts});
 }
 H48Row h48_preview(size_t id,double cap_t,const Eigen::Vector2d& uv,const Eigen::Vector3d& pm,const Eigen::Matrix3d& Rg,double sigma) const {
  H48Row rc;
  rc.live=bool(s->_clones_IMU.count(cap_t)); if(!rc.live)return rc;
  rc.bearing_reused=bearings_used.count({id,cap_t});rc.sp_reused=h48_used_sp.count({id,cap_t});
  rc.existing=is_landmark(id);
  if(rc.existing){
   rc.stage=2;auto f=s->_features_SLAM.at(id);std::vector<std::shared_ptr<ov_type::Type>> order={s->_imu,f};
   if(bias)throw std::invalid_argument("H48 no bias state");
   Eigen::MatrixXd P=ov_msckf::StateHelper::get_marginal_covariance(s,order);
   Eigen::Matrix3d S=P.block<3,3>(15,15)+Rg;
   Eigen::Vector3d r=pm-f->value();rc.nis=r.dot(S.ldlt().solve(r));rc.threshold=position_gate;
   rc.pass=repeat_position&&rc.nis<=position_gate;
   auto J=P.block<2,3>(3,15);Eigen::Matrix2d V=J*S.ldlt().solve(J.transpose());rc.influence=V.trace();
   rc.ie=V(0,0);rc.in=V(0,1);rc.inn=V(1,1);
   return rc;
  }
  if(abandoned.count(id))return rc;
  std::vector<Obs> obs;
  bool merged=false;
  auto pi=pending.find(id);
  if(pi!=pending.end())for(const auto& o:pi->second)if(s->_clones_IMU.count(o.stamp)){
   rc.prior++;obs.push_back(o);rc.sp_reused+=h48_used_sp.count({id,o.stamp})*(o.stamp!=cap_t);
   if(o.stamp==cap_t){
    merged=true;
    rc.have_stamp=1;
    if(obs.back().has_map){rc.stage=-1;return rc;}
    obs.back().has_map=true;obs.back().map=pm;
   }}
  if(!merged)obs.push_back(Obs{cap_t,uv,true,pm});
  rc.support=obs.size();
  Eigen::Vector3d L=Eigen::Vector3d::Zero();
  for(const auto& o:obs)if(o.has_map){L+=o.map;rc.maps++;}
  if(!rc.maps)return rc;
  L/=double(rc.maps);
  std::vector<Obs> usable;
  for(const auto& o:obs){if(depth_valid(o.stamp,L,false)&&depth_valid(o.stamp,L,s->_options.do_fej))usable.push_back(o);else rc.depth_fail++;}
  rc.usable=usable.size();
  if(rc.usable<min_obs||geo_ids.size()>=cap)return rc;
  const auto failed=failed_through.find(id);
  if(failed!=failed_through.end()&&std::none_of(usable.begin(),usable.end(),[&](const Obs& o){return o.stamp>failed->second;}))return rc;
  rc.stage=1;
  Eigen::LLT<Eigen::Matrix3d> chol(Rg);if(chol.info()!=Eigen::Success||bias)throw std::invalid_argument("H48 unverified noise");
  Eigen::Matrix3d W=chol.matrixL().solve(Eigen::Matrix3d::Identity());
  std::vector<double> st;std::vector<std::shared_ptr<ov_type::Type>> order;
  int rows=0;
  for(const auto& o:usable){st.push_back(o.stamp);order.push_back(s->_clones_IMU.at(o.stamp));rows+=2+(o.has_map?3:0);}
  Eigen::MatrixXd HR=Eigen::MatrixXd::Zero(rows,6*st.size()),HL=Eigen::MatrixXd::Zero(rows,3);
  Eigen::VectorXd r=Eigen::VectorXd::Zero(rows);
  int j=0;
  for(int k=0;k<int(usable.size());k++){
   const auto& o=usable[k];Eigen::MatrixXd Hc;Eigen::Matrix<double,2,3> Hf;linearize(o.stamp,L,Hc,Hf);
   HR.block(j,6*k,2,6)=Hc/sigma;HL.block(j,0,2,3)=Hf/sigma;r.segment(j,2)=(o.uv-project(o.stamp,L))/sigma;j+=2;
   if(o.has_map){HL.block(j,0,3,3)=W;r.segment(j,3)=W*(o.map-L);j+=3;}
  }
  ov_msckf::UpdaterHelper::nullspace_project_inplace(HL,HR,r);
  std::vector<std::shared_ptr<ov_type::Type>> all={s->_imu};all.insert(all.end(),order.begin(),order.end());
  Eigen::MatrixXd P=ov_msckf::StateHelper::get_marginal_covariance(s,all);
  Eigen::MatrixXd S=HR*P.bottomRightCorner(HR.cols(),HR.cols())*HR.transpose()+Eigen::MatrixXd::Identity(HR.rows(),HR.rows());
  rc.nis=r.dot(S.llt().solve(r));
  boost::math::chi_squared dis(rows);rc.threshold=boost::math::quantile(dis,.95);
  rc.pass=rc.nis<=rc.threshold;Eigen::MatrixXd J=P.block(3,15,2,HR.cols())*HR.transpose();
  Eigen::Matrix2d T=J*S.llt().solve(J.transpose());rc.influence=T.trace();rc.ie=T(0,0);rc.in=T(0,1);rc.inn=T(1,1);
  return rc;
 }

 bool repeat_position=true;   // [H27-2 diagnostic] false: a landmark gets geographic position measurements only when it is initialised
 bool retry_init=false;
 std::ostream* init_trace=nullptr;
 // [H27-2] Add the map-bias state. Call once, after the joint-initialisation landmarks are in the state and before the first
 // frame. Positions that came from map measurements (the IMU position and the landmarks of the joint initialisation) are
 // positions in the map frame: p_world = p_map - b. So every such position gets +Sigma_b, every pair of them +Sigma_b, and
 // each gets the cross-covariance -Sigma_b with b.
 void enable_bias(double sigma_h,double sigma_u,double length_m){
  if(bias||!(sigma_h>0)||!(sigma_u>0)||!s->_clones_IMU.empty())throw std::invalid_argument("map bias");
  bias=std::make_shared<ov_type::Vec>(3);bias->set_value(Eigen::Vector3d::Zero());bias->set_fej(Eigen::Vector3d::Zero());
  bias_cov=Eigen::Vector3d(sigma_h*sigma_h,sigma_h*sigma_h,sigma_u*sigma_u).asDiagonal();bias_length=length_m;
  ov_msckf::StateHelper::initialize_invertible(s,bias,{s->_imu},Eigen::MatrixXd::Zero(3,15),Eigen::MatrixXd::Identity(3,3),
   Eigen::MatrixXd::Identity(3,3)*sigma_h*sigma_h,Eigen::VectorXd::Zero(3));
  std::vector<std::shared_ptr<ov_type::Type>> order={s->_imu};std::vector<int> pos={3};int at=15;
  for(const auto& f:s->_features_SLAM){order.push_back(f.second);pos.push_back(at);at+=3;}
  order.push_back(bias);
  Eigen::MatrixXd P=ov_msckf::StateHelper::get_marginal_covariance(s,order);
  for(int a:pos){for(int c:pos)P.block<3,3>(a,c)+=bias_cov;P.block<3,3>(a,at)=-bias_cov;P.block<3,3>(at,a)=-bias_cov;}
  P.block<3,3>(at,at)=bias_cov;
  ov_msckf::StateHelper::set_initial_covariance(s,P,order);
 }
 bool has_bias() const {return bool(bias);}
 Eigen::Vector3d bias_value() const {return bias?Eigen::Vector3d(bias->value()):Eigen::Vector3d::Zero();}
 Eigen::Matrix3d bias_covariance() const {return bias?Eigen::Matrix3d(ov_msckf::StateHelper::get_marginal_covariance(s,{bias})):Eigen::Matrix3d::Zero();}
 // [H27-2] Gauss-Markov step of the map bias; call after the state has been propagated to stamp. The bias is a property of the
 // map along the route, so it decorrelates with the distance flown (state speed x dt), not with time.
 void propagate_bias(double stamp){
  if(!bias)return;
  if(bias_last<0){bias_last=stamp;return;}
  double dt=stamp-bias_last;bias_last=stamp;if(!(bias_length>0)||!(dt>0))return;
  double phi=std::exp(-s->_imu->vel().norm()*dt/bias_length);
  Eigen::MatrixXd Phi=Eigen::MatrixXd::Identity(3,3)*phi,Q=bias_cov*(1-phi*phi);
  ov_msckf::StateHelper::EKFPropagation(s,{bias},{bias},Phi,Q);
  Eigen::Vector3d b=bias->value()*phi;bias->set_value(b);bias->set_fej(b);
 }
 GeoUpdaterV2(std::shared_ptr<ov_msckf::State> state,size_t consecutive,size_t geographic,size_t landmark_cap,size_t minimum_observations,
   double bearing_chi2=5.991464547,double position_chi2=7.814727903)
  :s(state),nc(consecutive),ng(geographic),cap(landmark_cap),min_obs(minimum_observations),bearing_gate(bearing_chi2),position_gate(position_chi2){
  if(!nc||!ng||!min_obs)throw std::invalid_argument("empty window");
  for(const auto& f:s->_features_SLAM){last_seen[f.first]=s->_timestamp;geo_ids.insert(f.first);}   // joint-initialisation landmarks
 }
 size_t landmarks() const {return geo_ids.size();}
 size_t pending_count() const {return pending.size();}
 bool is_landmark(size_t id) const {return geo_ids.count(id)>0&&s->_features_SLAM.count(id)>0;}
 bool is_pending(size_t id) const {return pending.count(id)>0||abandoned.count(id)>0;}
 void retire(size_t id){
  if(!geo_ids.count(id)||!s->_features_SLAM.count(id))return;
  ov_msckf::StateHelper::marginalize(s,s->_features_SLAM.at(id));s->_features_SLAM.erase(id);geo_ids.erase(id);fail_count.erase(id);last_seen.erase(id);
 }
 void clone(double stamp,bool geographic){
  if(stamp!=s->_timestamp || s->_clones_IMU.count(stamp))throw std::invalid_argument("clone timestamp");
  ov_msckf::StateHelper::augment_clone(s,Eigen::Vector3d::Zero());retain(stamp,geographic);
 }
 void retain(double stamp,bool geographic){
  if(!s->_clones_IMU.count(stamp))throw std::invalid_argument("missing propagated clone");
  recent.push_back(stamp);
  if(geographic)geographic_frames.push_back(stamp);
  while(recent.size()>nc)recent.pop_front();while(geographic_frames.size()>ng)geographic_frames.pop_front();
  std::set<double> keep(recent.begin(),recent.end());keep.insert(geographic_frames.begin(),geographic_frames.end());
  for(auto it=s->_clones_IMU.begin();it!=s->_clones_IMU.end();){if(!keep.count(it->first)){ov_msckf::StateHelper::marginalize(s,it->second);it=s->_clones_IMU.erase(it);}else ++it;}
  // pending observations whose clone left the state can no longer be used for delayed initialisation
  for(auto it=pending.begin();it!=pending.end();){
   auto& obs=it->second;obs.erase(std::remove_if(obs.begin(),obs.end(),[&](const Obs&o){return !s->_clones_IMU.count(o.stamp);}),obs.end());
   if(obs.empty()){failed_through.erase(it->first);stats.pending_dropped++;it=pending.erase(it);}else ++it;
  }
 }
 bool depth_valid(double stamp,const Eigen::Vector3d&p,bool fej) const {
  auto c=s->_clones_IMU.at(stamp);auto ext=s->_calib_IMUtoCAM.at(0);
  Eigen::Matrix3d R=fej ? c->Rot_fej() : c->Rot();
  Eigen::Vector3d t=fej ? c->pos_fej() : c->pos();
  Eigen::Vector3d pc=ext->Rot()*R*(p-t)+ext->pos();
  return pc.allFinite() && pc.z()>1e-6;
 }
 Eigen::Vector2d project(double stamp,const Eigen::Vector3d&p) const {
  auto c=s->_clones_IMU.at(stamp);auto ext=s->_calib_IMUtoCAM.at(0);
  Eigen::Vector3d pc=ext->Rot()*c->Rot()*(p-c->pos())+ext->pos();
  if(pc.z()<=1e-6)throw std::invalid_argument("nonpositive depth");return pc.head<2>()/pc.z();
 }
 Eigen::Vector2d linearize(double stamp,const Eigen::Vector3d&p,Eigen::MatrixXd&H,Eigen::Matrix<double,2,3>&Hf) const {
  auto c=s->_clones_IMU.at(stamp);auto ext=s->_calib_IMUtoCAM.at(0);
  Eigen::Matrix3d Rc=s->_options.do_fej ? c->Rot_fej() : c->Rot();
  Eigen::Vector3d tc=s->_options.do_fej ? c->pos_fej() : c->pos();
  Eigen::Vector3d pi=Rc*(p-tc),pc=ext->Rot()*pi+ext->pos();
  if(pc.z()<=1e-6)throw std::invalid_argument("nonpositive depth");
  Eigen::Matrix<double,2,3> J;J<<1/pc.z(),0,-pc.x()/(pc.z()*pc.z()),0,1/pc.z(),-pc.y()/(pc.z()*pc.z());
  H.resize(2,6);H.leftCols(3)=J*ext->Rot()*ov_core::skew_x(pi);H.rightCols(3)=-J*ext->Rot()*Rc;Hf=J*ext->Rot()*Rc;
  return pc.head<2>()/pc.z();
 }
 // A keyframe (or linked frame) observation of a track that is not yet a landmark. Returns true when the
 // track was initialised by this observation (갱신 결정 1, 운용 결정 6: >= min_obs observations).
 bool observe_pending(size_t id,double stamp,const Eigen::Vector2d&uv,bool has_map,const Eigen::Vector3d&map,const Eigen::Matrix3d&Rg,double sigma){
  if(!s->_clones_IMU.count(stamp))return false;
  if(abandoned.count(id))return false;
  auto& obs=pending[id];
  for(auto& o:obs)if(o.stamp==stamp){if(has_map&&!o.has_map){o.has_map=true;o.map=map;}return try_initialize(id,Rg,sigma,stamp,has_map?'G':'K');}
  obs.push_back(Obs{stamp,uv,has_map,map});last_seen[id]=std::max(last_seen[id],stamp);
  return try_initialize(id,Rg,sigma,stamp,has_map?'G':'K');
 }
 bool try_initialize(size_t id,const Eigen::Matrix3d&Rg,double sigma,double stamp,char operation){
  auto it=pending.find(id);if(it==pending.end())return false;
  std::vector<Obs> obs;int maps=0;
  for(const auto& o:it->second)if(s->_clones_IMU.count(o.stamp)){obs.push_back(o);maps+=o.has_map;}
  const auto failed=failed_through.find(id);
  const int attempt=failed==failed_through.end()?1:2;
  auto record=[&](const char* outcome,size_t usable,int rows,double nis){
   if(init_trace)*init_trace<<operation<<','<<stamp<<','<<s->_timestamp<<','<<id<<','<<obs.size()<<','<<maps<<','<<usable<<','<<attempt<<','<<outcome<<','<<rows<<','<<nis<<'\n';
  };
  if(obs.size()<min_obs||maps<1)return false;
  if(geo_ids.size()>=cap){stats.init_waiting_cap++;record("cap",0,0,0.0);return false;}
  if(sigma<=0||!Rg.allFinite())throw std::invalid_argument("noise");
  Eigen::LLT<Eigen::Matrix3d> chol(Rg);if(chol.info()!=Eigen::Success)throw std::invalid_argument("Rg not SPD");
  Eigen::Matrix3d W=chol.matrixL().solve(Eigen::Matrix3d::Identity());
  Eigen::Vector3d L=Eigen::Vector3d::Zero();for(const auto& o:obs)if(o.has_map)L+=o.map;L/=double(maps);
  std::vector<Obs> usable;for(const auto& o:obs){if(depth_valid(o.stamp,L,false)&&depth_valid(o.stamp,L,s->_options.do_fej))usable.push_back(o);else stats.depth_rejected++;}
  if(usable.size()<min_obs){record("depth",usable.size(),0,0.0);return false;}
  // A same-keyframe map-row upgrade does not count as a new observation.
  if(failed!=failed_through.end()&&std::none_of(usable.begin(),usable.end(),[&](const Obs& o){return o.stamp>failed->second;})){
   record("await_new_frame",usable.size(),0,0.0);
   return false;
  }
  std::vector<double> stamps;for(const auto& o:usable)if(std::find(stamps.begin(),stamps.end(),o.stamp)==stamps.end())stamps.push_back(o.stamp);
  std::vector<std::shared_ptr<ov_type::Type>> order;for(double t:stamps)order.push_back(s->_clones_IMU.at(t));
  int rows=0;for(const auto& o:usable)rows+=2+(o.has_map?3:0);
  // [H27-2] with the map bias a map position measures p_f + b: the landmark starts at the mean map position minus the bias
  // estimate, and b is one more measured variable of the map rows
  const int nb=bias?3:0;if(bias){order.push_back(bias);L-=bias->value();}
  Eigen::MatrixXd HR=Eigen::MatrixXd::Zero(rows,6*stamps.size()+nb),HL=Eigen::MatrixXd::Zero(rows,3),R=Eigen::MatrixXd::Identity(rows,rows);Eigen::VectorXd r=Eigen::VectorXd::Zero(rows);
  int row=0;
  for(const auto& o:usable){
   Eigen::MatrixXd Hc;Eigen::Matrix<double,2,3> Hf;linearize(o.stamp,L,Hc,Hf);auto pred=project(o.stamp,L);
   size_t k=std::find(stamps.begin(),stamps.end(),o.stamp)-stamps.begin();
   HR.block(row,6*k,2,6)=Hc/sigma;HL.block(row,0,2,3)=Hf/sigma;r.segment(row,2)=(o.uv-pred)/sigma;row+=2;
   if(o.has_map){HL.block(row,0,3,3)=W;
    if(bias){HR.block(row,6*stamps.size(),3,3)=W;r.segment(row,3)=W*(o.map-L-bias->value());}else r.segment(row,3)=W*(o.map-L);
    row+=3;}
  }
  auto f=std::make_shared<ov_type::Landmark>(3);f->_featid=id;f->_feat_representation=ov_type::LandmarkRepresentation::GLOBAL_3D;f->set_value(L);f->set_fej(L);
  Eigen::MatrixXd prior;
  if(init_trace)prior=ov_msckf::StateHelper::get_marginal_covariance(s,order);
  bool ok=ov_msckf::StateHelper::initialize(s,f,order,HR,HL,R,r,1.0);
  if(init_trace){
   // initialize rotates HR and r in place. Read its actual null-space rows against the saved prior.
   const auto Hup=HR.bottomRows(rows-3);
   const auto residual=r.tail(rows-3);
   const Eigen::MatrixXd innovation=Hup*prior*Hup.transpose()+R.bottomRightCorner(rows-3,rows-3);
   record(ok?"accepted":"gate",usable.size(),rows,residual.dot(innovation.llt().solve(residual)));
  }
  if(ok){s->_features_SLAM[id]=f;geo_ids.insert(id);fail_count[id]=0;for(const auto& o:usable)bearings_used.insert({id,o.stamp});stats.initialized++;}
  else{
   stats.init_rejected++;
   if(retry_init&&failed==failed_through.end()){
    const auto newest=std::max_element(obs.begin(),obs.end(),[](const Obs& a,const Obs& b){return a.stamp<b.stamp;});
    failed_through.emplace(id,newest->stamp);
    return false;
   }
   if(retry_init)abandoned.insert(id);
  }
  failed_through.erase(id);
  pending.erase(id);
  return ok;
 }
 // Geographic position measurement of an existing landmark (paper Eq. 40-1; one per re-match, 갱신 결정 2).
 bool geographic(size_t id,const Eigen::Vector3d&z,const Eigen::Matrix3d&R){
  if(!is_landmark(id))return false;
  auto f=s->_features_SLAM.at(id);Eigen::Vector3d r=z-f->value();
  if(!R.allFinite()||Eigen::LLT<Eigen::Matrix3d>(R).info()!=Eigen::Success)throw std::invalid_argument("Rg not SPD");
  if(bias){   // [H27-2] z = p_f + b + n_g
   r-=bias->value();std::vector<std::shared_ptr<ov_type::Type>> order={f,bias};
   Eigen::MatrixXd H(3,6);H<<Eigen::Matrix3d::Identity(),Eigen::Matrix3d::Identity();
   Eigen::MatrixXd Pb=ov_msckf::StateHelper::get_marginal_covariance(s,order);Eigen::Matrix3d Sb=H*Pb*H.transpose()+R;double nisb=r.dot(Sb.ldlt().solve(r));
   if(!(nisb<=position_gate)){fail_count[id]++;stats.position_rejected++;return false;}
   ov_msckf::StateHelper::EKFUpdate(s,order,H,r,R);stats.position_ok++;return true;
  }
  auto P=ov_msckf::StateHelper::get_marginal_covariance(s,{f});Eigen::Matrix3d S=P+R;double nis=r.dot(S.ldlt().solve(r));
  if(!(nis<=position_gate)){fail_count[id]++;stats.position_rejected++;return false;}
  ov_msckf::StateHelper::EKFUpdate(s,{f},Eigen::Matrix3d::Identity(),r,R);stats.position_ok++;return true;
 }
 bool bearing(size_t id,double stamp,const Eigen::Vector2d&uv,double sigma){
  if(!s->_clones_IMU.count(stamp)||!is_landmark(id)||bearings_used.count({id,stamp}))return false;
  auto f=s->_features_SLAM.at(id);
  if(!depth_valid(stamp,f->value(),false)||!depth_valid(stamp,s->_options.do_fej ? f->fej() : f->value(),s->_options.do_fej)){
   stats.depth_rejected++;std::cerr<<"geo_depth_rejected,bearing,"<<id<<","<<stamp<<"\n";return false;
  }
  Eigen::MatrixXd Hc;Eigen::Matrix<double,2,3>Hf;linearize(stamp,s->_options.do_fej ? f->fej() : f->value(),Hc,Hf);auto pred=project(stamp,f->value());
  Eigen::MatrixXd H(2,9);H<<Hc,Hf;Eigen::Vector2d r=uv-pred;auto R=Eigen::Matrix2d::Identity()*sigma*sigma;
  auto P=ov_msckf::StateHelper::get_marginal_covariance(s,{s->_clones_IMU.at(stamp),f});
  Eigen::Matrix2d S=H*P*H.transpose()+R;double nis=r.dot(S.ldlt().solve(r));
  std::cerr<<"bearing_diag,"<<id<<","<<stamp<<","<<s->_timestamp<<","<<r.x()<<","<<r.y()<<","<<S(0,0)<<","<<S(1,1)<<","<<nis<<"\n";
  bearings_used.insert({id,stamp});
  if(!(nis<=bearing_gate)){fail_count[id]++;stats.bearing_rejected++;return false;}
  ov_msckf::StateHelper::EKFUpdate(s,{s->_clones_IMU.at(stamp),f},H,r,R);stats.bearing_ok++;return true;
 }
 void seen(size_t id,double stamp){last_seen[id]=std::max(last_seen.count(id)?last_seen[id]:-1e300,stamp);}
 // OpenVINS VioManager.cpp:471-475 analogue: landmarks whose track was not seen at the previous keyframe are lost;
 // landmarks with more than one failed update are removed.
 void manage(double previous_keyframe){
  std::vector<size_t> drop;
  for(size_t id:geo_ids){
   if(!last_seen.count(id)||last_seen[id]<previous_keyframe){drop.push_back(id);stats.retired_lost++;}
   else if(fail_count[id]>1){drop.push_back(id);stats.retired_failed++;}}
  for(size_t id:drop)retire(id);
  for(auto it=pending.begin();it!=pending.end();){
   if(!last_seen.count(it->first)||last_seen[it->first]<previous_keyframe){failed_through.erase(it->first);stats.pending_dropped++;it=pending.erase(it);}else ++it;}
  for(auto it=abandoned.begin();it!=abandoned.end();){
   if(last_seen.at(*it)<previous_keyframe)it=abandoned.erase(it);else ++it;}
 }
};
}
