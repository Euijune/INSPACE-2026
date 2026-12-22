// GeoVINS V2 (H23) online filter: V1 line protocol (third_party/h17_runtime/geovins/native_online.cpp) with the
// GeoSLAM landmark changes of GEOVINS_UPDATE_PLAN.ko.md 3절 (geo_update_v2.h) and chi-square 95 % x 1 MSCKF gates.
//   I t wx wy wz ax ay az              live IMU sample
//   F frame t kf n [id u v]*            propagate to t, clone (kf=1 keeps it in the keyframe window), KLT MSCKF update
//   G src_t n [id u v e n z]*           geographic map observations of keyframe src_t; id = SuperPoint track ID
//   B t n [id u v]*                     KLT link of geographic landmarks from the keyframe to the clone at t
//   K kt pt n [id u v pu pv new geo]*   SuperPoint tracks between keyframes pt and kt; geo=1 marks a map-track ID
//   E                                   finish
// Replies: F -> "S frame t p q v P(225)"; G -> "A init bearing_ok position_ok bearing_rej position_rej init_rej slam pending";
//          B -> "A 0 bearing_ok bearing_rej"; K -> "A bearing_ok bearing_rej msckf lost failed"; I -> "A 0 0".
// argv: input init_dir out_csv vio|geo max_depth max_track geo_sigma_px sp_sigma_px landmark_cap live min_obs [slam_cap slam_delay_s slam_in_update msckf_min_obs msckf_cap]
// V3 (plan 15절 V3 결정 10, 11): msckf_min_obs 2 (OpenVINS UpdaterMSCKF) and at most msckf_cap KLT features per MSCKF update, longest tracks
// first as OpenVINS VioManager.cpp:505-524. Defaults (3, 0 = no cap) and slam_cap 0 reproduce H22-5 V2.
// 2026-11-07 (GEOVINS_UPDATE_PLAN.ko.md 14절): general SLAM features (paper Eq. 4, x_S) from FAST+KLT tracks that reach max_track while
// still tracked, with OpenVINS UpdaterSLAM delayed initialisation / direct update / lost-or-failed removal. slam_cap 0 = off (H22-5 V2).
// K replies append: slam_features slam_promoted slam_init_failed slam_updated slam_rejected slam_marg_lost slam_marg_failed klt_msckf_total
// (KLT features used by MSCKF updates) klt_msckf_passed (handed to the updater, before its triangulation checks).
// [H24-4, 2026-11-13] GAZEBO_ALIGNED_GEOVINS_FEATURE_LOG=1 writes <input>/feature_log.csv: one row per point the filter received or used,
// op,t,id,u,v,kind,ok (t = capture time the pixel belongs to). Off by default; the filter itself is unchanged.
//   F: klt (every KLT track), slam_meas (ok = passed the SLAM update), slam_promote (ok = delayed init succeeded),
//      msckf (track handed to the MSCKF update at its last observation; ok = used after the updater's checks)
//   G: geo_obs_bearing / geo_obs_position (landmark re-match; ok = passed the gate; a bearing already used by K for the same keyframe
//      also reports 0), geo_obs_pending (ok = initialised now)
//   K: geo_kf_bearing (ok = passed), geo_kf_pending (ok = initialised now), sp_link (SuperPoint keyframe link handed to MSCKF tracks),
//      sp_msckf (SuperPoint track handed to the MSCKF update at its last observation; ok = used)
//   B: geo_link_bearing (KLT link keyframe -> newest frame; ok = passed)
// [H27-2, 2026-11-16] Measurement-model options for the geographic position measurements, read from the environment; unset = V3.
//   GAZEBO_ALIGNED_GEOVINS_MAP_BIAS="sigma_h,sigma_u,length_m"  map-bias state shared by the position measurements (geo_update_v2.h);
//                                                              length_m <= 0 keeps the bias constant
//   GAZEBO_ALIGNED_GEOVINS_MAP_BIAS_LOG=1                       writes <input>/map_bias_log.csv (t, bias, bias variances) per frame
//   GAZEBO_ALIGNED_GEOVINS_MAP_SIGMA_SCALE=x   (diagnostic)     multiplies the position measurement sigma (1, 1, 2 m) by x
//   GAZEBO_ALIGNED_GEOVINS_MAP_REPEAT=0        (diagnostic)     position measurements only when a landmark is initialised
#include "geo_update_v2.h"
#include "joint_state_v2.h"
#include "state/Propagator.h"
#include "update/UpdaterMSCKF.h"
#include "update/UpdaterSLAM.h"
#include "feat/Feature.h"
#include "feat/FeatureInitializerOptions.h"
#include "cam/CamRadtan.h"
#include <fstream>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <cstdlib>
static double now_s(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int main(int argc,char**argv){
 if(argc<9){std::cerr<<"usage: input init_dir out_csv vio|geo max_depth max_track geo_sigma_px sp_sigma_px [landmark_cap] [live] [min_obs] [slam_cap slam_delay_s slam_in_update msckf_min_obs msckf_cap]\n";return 2;}
 std::string input=argv[1],initdir=argv[2];bool fuse=std::string(argv[4])=="geo";double max_depth=std::stod(argv[5]);int max_track=std::stoi(argv[6]);double geo_sigma_px=std::stod(argv[7]),sp_sigma_px=std::stod(argv[8]);
 auto s=h23::make_state();std::ifstream init(initdir+"/init.txt");double start,fx,fy,cx,cy;init>>start>>fx>>fy>>cx>>cy;Eigen::Matrix3d R;
 for(int r=0;r<3;r++)for(int c=0;c<3;c++)init>>R(r,c);Eigen::VectorXd x=Eigen::VectorXd::Zero(16);x.head(4)=ov_core::rot_2_quat(R);for(int i=4;i<10;i++)init>>x(i);if(!init)return 3;
 std::ifstream bias(initdir+"/bias.txt");if(bias){for(int j=10;j<16;j++)bias>>x(j);if(!bias)return 5;}
 s->_imu->set_value(x);s->_imu->set_fej(x);s->_timestamp=start;
 Eigen::MatrixXd P=Eigen::MatrixXd::Identity(15,15);
 std::ifstream cov(initdir+"/initial_covariance.txt");if(!cov)return 6;for(int row=0;row<15;row++)for(int col=0;col<15;col++)cov>>P(row,col);if(!cov||!P.allFinite()||Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(P).eigenvalues().minCoeff()<=0)return 6;
 ov_msckf::StateHelper::set_initial_covariance(s,P,{s->_imu});
 int cam_w,cam_h;Eigen::Matrix3d Ric;Eigen::Vector3d pIinC;double n_w,n_a,n_wb,n_ab,gravity;Eigen::Vector3d map_sigma;
 {std::ifstream cfg(input+"/native_config.txt");if(!cfg){std::cerr<<"missing native_config.txt\n";return 11;}cfg>>cam_w>>cam_h;for(int r=0;r<3;r++)for(int c=0;c<3;c++)cfg>>Ric(r,c);cfg>>pIinC.x()>>pIinC.y()>>pIinC.z();cfg>>n_w>>n_a>>n_wb>>n_ab>>gravity>>map_sigma.x()>>map_sigma.y()>>map_sigma.z();if(!cfg){std::cerr<<"bad native_config.txt\n";return 12;}}
 auto cam=std::make_shared<ov_core::CamRadtan>(cam_w,cam_h);Eigen::Matrix<double,8,1>k;k<<fx,fy,cx,cy,0,0,0,0;cam->set_value(k);s->_cam_intrinsics_cameras[0]=cam;s->_cam_intrinsics.at(0)->set_value(k);s->_cam_intrinsics.at(0)->set_fej(k);
 Eigen::VectorXd ext(7);ext.head(4)=ov_core::rot_2_quat(Ric);ext.tail(3)=pIinC;s->_calib_IMUtoCAM.at(0)->set_value(ext);s->_calib_IMUtoCAM.at(0)->set_fej(ext);
 int bootstrap_landmarks=h23::import_joint_landmarks(s,initdir);
 size_t landmark_cap=argc>9?std::stoul(argv[9]):size_t(50);        // 갱신 결정 6: OpenVINS example config max_slam 50
 const bool live_input=argc>10 && std::string(argv[10])=="live";
 size_t min_obs=argc>11?std::stoul(argv[11]):size_t(3);              // 운용 결정 6
 const size_t sp_link_cap=100;                                       // SuperPoint MSCKF links per keyframe (V1 value kept)
 size_t slam_cap=argc>12?std::stoul(argv[12]):size_t(0);           // 14절 SLAM 결정 1 (0 = no general SLAM features)
 double slam_delay=argc>13?std::stod(argv[13]):2.0;                // 14절 SLAM 결정 2: OpenVINS dt_slam_delay code default, from filter start
 size_t slam_in_update=argc>14?std::stoul(argv[14]):size_t(25);    // 14절 SLAM 결정 4: max_slam_in_update of all OpenVINS example configs
 if(!slam_in_update)slam_in_update=1;
 size_t msckf_min_obs=argc>15?std::stoul(argv[15]):size_t(3);     // 15절 V3 결정 10 (V2: 3, OpenVINS: 2)
 size_t msckf_cap=argc>16?std::stoul(argv[16]):size_t(0);         // 15절 V3 결정 11 (V2: none, V3: 100 like OpenVINS max_msckf_in_update)
 if(msckf_min_obs<2)msckf_min_obs=2;
 // KLT track ID + offset: above OpenVINS ArUco IDs (featid < 4*max_aruco_features is treated as ArUco) and the SuperPoint track IDs
 // (from 10,000,000) used by GeoSLAM, and still inside int range because OpenVINS compares (int)featid.
 const size_t SLAM_ID_OFFSET=1000000000;
 ov_msckf::NoiseManager noise;noise.sigma_w=n_w;noise.sigma_a=n_a;noise.sigma_wb=n_wb;noise.sigma_ab=n_ab;ov_msckf::Propagator prop(noise,gravity);
 std::ifstream im(input+"/imu.csv");if(!im && !live_input){std::cerr<<"missing IMU file\n";return 7;}std::string line;std::getline(im,line);while(std::getline(im,line)){std::replace(line.begin(),line.end(),',',' ');std::istringstream z(line);ov_core::ImuData m;z>>m.timestamp>>m.wm.x()>>m.wm.y()>>m.wm.z()>>m.am.x()>>m.am.y()>>m.am.z();prop.feed_imu(m);}
 // 갱신 결정 5: chi-square 95 % quantile x 1 for every MSCKF update (OpenVINS example configs up_msckf_chi2_multipler 1).
 ov_msckf::UpdaterOptions opt;opt.sigma_pix=1.5;opt.sigma_pix_sq=2.25;opt.chi2_multipler=1.;ov_core::FeatureInitializerOptions fi;fi.max_dist=max_depth;ov_msckf::UpdaterMSCKF msckf(opt,fi);
 ov_msckf::UpdaterOptions opt_sp;opt_sp.sigma_pix=sp_sigma_px;opt_sp.sigma_pix_sq=sp_sigma_px*sp_sigma_px;opt_sp.chi2_multipler=1.;ov_msckf::UpdaterMSCKF msckf_sp(opt_sp,fi);
 // 14절: the KLT measurement noise (1.5 px) and chi-square 95 % x 1 (갱신 결정 5) also for general SLAM features; GLOBAL_3D (StateOptions default)
 ov_msckf::UpdaterOptions opt_slam=opt,opt_aruco=opt;ov_msckf::UpdaterSLAM slam(opt_slam,opt_aruco,fi);
 std::set<size_t> klt_slam;int slam_promoted=0,slam_init_failed=0,slam_updated=0,slam_rejected=0,slam_marg_lost=0,slam_marg_failed=0;double t_slam=0;
 h23::GeoUpdaterV2 geo(s,std::max(12,max_track+2),3,landmark_cap,min_obs);std::map<size_t,std::shared_ptr<ov_core::Feature>> live,live_sp;
 // [H27-2] measurement-model options
 double map_sigma_scale=1.;if(const char* e=std::getenv("GAZEBO_ALIGNED_GEOVINS_MAP_SIGMA_SCALE")){if(*e)map_sigma_scale=std::stod(e);}
 if(!(map_sigma_scale>0)){std::cerr<<"bad GAZEBO_ALIGNED_GEOVINS_MAP_SIGMA_SCALE\n";return 17;}
 if(const char* e=std::getenv("GAZEBO_ALIGNED_GEOVINS_MAP_REPEAT")){if(std::string(e)=="0")geo.repeat_position=false;}
 std::string map_bias_text;std::ofstream blog;
 if(const char* e=std::getenv("GAZEBO_ALIGNED_GEOVINS_MAP_BIAS")){map_bias_text=e;}
 if(!map_bias_text.empty()){
  std::string v=map_bias_text;std::replace(v.begin(),v.end(),',',' ');std::istringstream z(v);double sh,su,len;z>>sh>>su>>len;
  if(!z||!(sh>0)||!(su>0)){std::cerr<<"bad GAZEBO_ALIGNED_GEOVINS_MAP_BIAS\n";return 17;}
  if(fuse)geo.enable_bias(sh,su,len);
  const char* bl=std::getenv("GAZEBO_ALIGNED_GEOVINS_MAP_BIAS_LOG");
  if(fuse&&bl&&std::string(bl)=="1"){blog.open(input+"/map_bias_log.csv");blog<<"time,b_e,b_n,b_u,var_e,var_n,var_u\n"<<std::setprecision(12);}
 }
 Eigen::Matrix3d Rg=(map_sigma*map_sigma_scale).cwiseAbs2().asDiagonal();double sigma_n=geo_sigma_px/fx;
 std::ofstream out(argv[3]);out<<"frame,time,x,y,z,qx,qy,qz,qw,var_x,var_y,var_z,geo_initialized,geo_bearing,msckf_features,cam_cov_xx,cam_cov_xy,cam_cov_xz,cam_cov_yy,cam_cov_yz,cam_cov_zz,slam_features\n"<<std::setprecision(17);
 const char* flog_env=std::getenv("GAZEBO_ALIGNED_GEOVINS_FEATURE_LOG");const bool feature_log=flog_env&&std::string(flog_env)=="1";std::ofstream flog;
 if(feature_log){flog.open(input+"/feature_log.csv");flog<<"op,t,id,u,v,kind,ok\n"<<std::setprecision(17);}
 auto frow=[&](char op,double t,size_t id,double u,double v,const char* kind,int ok){if(feature_log)flog<<op<<","<<t<<","<<id<<","<<u<<","<<v<<","<<kind<<","<<ok<<"\n";};
 auto flast=[&](char op,const std::shared_ptr<ov_core::Feature>& f,size_t id,const char* kind,int ok){if(feature_log&&!f->timestamps[0].empty())frow(op,f->timestamps[0].back(),id,f->uvs[0].back().x(),f->uvs[0].back().y(),kind,ok);};
 std::cout<<std::setprecision(17);int total_link=0,total_msckf=0,total_sp=0,total_msckf_passed=0;bool started=false;double t_prop=0,t_msckf=0,t_out=0,t_k=0;
 auto observe=[&](std::map<size_t,std::shared_ptr<ov_core::Feature>>&pool,size_t id,double t,double u,double v){
  if(!pool.count(id)){auto f=std::make_shared<ov_core::Feature>();f->featid=id;f->to_delete=false;pool[id]=f;}
  float uf=u,vf=v;
  auto f=pool[id];f->timestamps[0].push_back(t);f->uvs[0].push_back(Eigen::Vector2f(uf,vf));Eigen::Vector2f n((uf-cx)/fx,(vf-cy)/fy);f->uvs_norm[0].push_back(n);};
 while(std::getline(std::cin,line)){
  std::istringstream z(line);std::string cmd;z>>cmd;
  if(cmd=="E")break;
  if(cmd=="I"){
   if(!live_input){std::cerr<<"live IMU disabled\n";return 15;}
   ov_core::ImuData m;z>>m.timestamp>>m.wm.x()>>m.wm.y()>>m.wm.z()>>m.am.x()>>m.am.y()>>m.am.z();
   if(!z||!std::isfinite(m.timestamp)||!m.wm.allFinite()||!m.am.allFinite()){std::cerr<<"invalid IMU\n";return 16;}
   prop.feed_imu(m);std::cout<<"A 0 0"<<std::endl;continue;
  }
  if(cmd=="F"){
   int frame,kf,n;double t;z>>frame>>t>>kf>>n;
   double c0=now_s();
   if(!started){if(t<start-1e-9 || (!live_input && std::abs(t-start)>1e-9)){std::cerr<<"first frame must follow initialization (offline: exact endpoint)\n";return 13;}if(t>start+1e-9){prop.propagate_and_clone(s,t);geo.retain(t,kf);}else{geo.clone(t,kf);}started=true;}
   else{prop.propagate_and_clone(s,t);geo.retain(t,kf);}
   geo.propagate_bias(t);   // [H27-2] no-op without the map-bias state
   double c1=now_s();t_prop+=c1-c0;
   std::set<size_t> current;std::vector<std::shared_ptr<ov_core::Feature>> slam_meas;
   for(int j=0;j<n;j++){size_t id;double u,v;z>>id>>u>>v;current.insert(id);frow('F',t,id,u,v,"klt",1);
    if(klt_slam.count(id)){   // new measurement of a general SLAM feature: used once, in this frame's SLAM update
     auto f=std::make_shared<ov_core::Feature>();f->featid=SLAM_ID_OFFSET+id;f->to_delete=false;float uf=u,vf=v;
     f->timestamps[0].push_back(t);f->uvs[0].push_back(Eigen::Vector2f(uf,vf));f->uvs_norm[0].push_back(Eigen::Vector2f((uf-cx)/fx,(vf-cy)/fy));slam_meas.push_back(f);}
    else observe(live,id,t,u,v);}
   // 14절, OpenVINS VioManager.cpp:459-476: SLAM features not tracked into this frame or with more than one failed update leave the state
   for(size_t id:klt_slam){auto lm=s->_features_SLAM.at(SLAM_ID_OFFSET+id);
    if(!current.count(id)){lm->should_marg=true;slam_marg_lost++;}else if(lm->update_fail_count>1){lm->should_marg=true;slam_marg_failed++;}}
   if(!klt_slam.empty())ov_msckf::StateHelper::marginalize_slam(s);   // only flagged landmarks; GeoSLAM landmarks are never flagged
   for(auto it=klt_slam.begin();it!=klt_slam.end();){if(!s->_features_SLAM.count(SLAM_ID_OFFSET+*it))it=klt_slam.erase(it);else ++it;}
   slam_meas.erase(std::remove_if(slam_meas.begin(),slam_meas.end(),[&](const std::shared_ptr<ov_core::Feature>&f){return !s->_features_SLAM.count(f->featid);}),slam_meas.end());
   // KLT tracks that end here go to MSCKF; tracks that reach max_track while still tracked are promoted while SLAM slots are free
   // (OpenVINS VioManager.cpp:411-452: tracks longer than the window, after dt_slam_delay)
   std::vector<std::shared_ptr<ov_core::Feature>> ready,promote;const bool slam_open=slam_cap>0&&t-start>=slam_delay;
   for(auto it=live.begin();it!=live.end();){auto f=it->second;bool lost=!current.count(it->first),full=f->timestamps[0].size()>=size_t(max_track);
    if(lost||full){
     if(!lost&&full&&slam_open&&klt_slam.size()+promote.size()<slam_cap){auto g=std::make_shared<ov_core::Feature>(*f);g->featid=SLAM_ID_OFFSET+it->first;promote.push_back(g);}
     else if(f->timestamps[0].size()>=msckf_min_obs)ready.push_back(f);
     it=live.erase(it);}
    else ++it;}
   if(msckf_cap>0&&ready.size()>msckf_cap){   // keep the longest tracks (OpenVINS sorts by measurement count and drops the front)
    std::stable_sort(ready.begin(),ready.end(),[](const std::shared_ptr<ov_core::Feature>&a,const std::shared_ptr<ov_core::Feature>&b){return a->timestamps[0].size()<b->timestamps[0].size();});
    ready.erase(ready.begin(),ready.end()-msckf_cap);}
   total_msckf_passed+=ready.size();   // handed to the MSCKF updater (it removes the ones it cannot triangulate)
   std::vector<std::shared_ptr<ov_core::Feature>> handed=feature_log?ready:std::vector<std::shared_ptr<ov_core::Feature>>();
   if(!ready.empty()){msckf.update(s,ready);total_msckf+=ready.size();}
   if(feature_log){std::set<size_t> used;for(const auto& f:ready)used.insert(f->featid);for(const auto& f:handed)flast('F',f,f->featid,"msckf",used.count(f->featid)>0);}
   double c2=now_s();t_msckf+=c2-c1;
   // SLAM update in sequential groups of slam_in_update (VioManager.cpp:530-543), then delayed initialisation of promoted tracks (:547)
   for(size_t i=0;i<slam_meas.size();i+=slam_in_update){
    std::vector<std::shared_ptr<ov_core::Feature>> group(slam_meas.begin()+i,slam_meas.begin()+std::min(slam_meas.size(),i+slam_in_update));
    size_t before=group.size();std::vector<std::shared_ptr<ov_core::Feature>> sent=feature_log?group:std::vector<std::shared_ptr<ov_core::Feature>>();
    slam.update(s,group);slam_updated+=group.size();slam_rejected+=before-group.size();
    if(feature_log){std::set<size_t> used;for(const auto& f:group)used.insert(f->featid);for(const auto& f:sent)flast('F',f,f->featid-SLAM_ID_OFFSET,"slam_meas",used.count(f->featid)>0);}}
   if(!promote.empty()){std::vector<size_t> ids;for(const auto& g:promote)ids.push_back(g->featid-SLAM_ID_OFFSET);
    std::vector<std::shared_ptr<ov_core::Feature>> promoted=feature_log?promote:std::vector<std::shared_ptr<ov_core::Feature>>();
    slam.delayed_init(s,promote);
    for(size_t id:ids){if(s->_features_SLAM.count(SLAM_ID_OFFSET+id)){klt_slam.insert(id);slam_promoted++;}else slam_init_failed++;}
    for(const auto& g:promoted)flast('F',g,g->featid-SLAM_ID_OFFSET,"slam_promote",s->_features_SLAM.count(g->featid)>0);}
   t_slam+=now_s()-c2;c2=now_s();
   auto p=s->_imu->pos();auto q=s->_imu->quat();P=ov_msckf::StateHelper::get_marginal_covariance(s,{s->_imu});if(!p.allFinite()||!P.allFinite()){std::cerr<<"nonfinite state\n";return 4;}
   Eigen::Matrix<double,3,6> Jcam;Jcam.leftCols(3)=s->_imu->Rot().transpose()*ov_core::skew_x(Ric.transpose()*ext.tail(3));Jcam.rightCols(3).setIdentity();Eigen::Matrix3d Ccam=Jcam*P.topLeftCorner(6,6)*Jcam.transpose();
   out<<frame<<","<<t<<","<<p.x()<<","<<p.y()<<","<<p.z()<<","<<q.x()<<","<<q.y()<<","<<q.z()<<","<<q.w()<<","<<P(3,3)<<","<<P(4,4)<<","<<P(5,5)<<","<<geo.stats.initialized<<","<<geo.stats.bearing_ok<<","<<total_msckf<<","<<Ccam(0,0)<<","<<Ccam(0,1)<<","<<Ccam(0,2)<<","<<Ccam(1,1)<<","<<Ccam(1,2)<<","<<Ccam(2,2)<<","<<klt_slam.size()<<"\n";
   t_out+=now_s()-c2;
   if(blog.is_open()){auto b=geo.bias_value();auto Pb=geo.bias_covariance();blog<<t<<","<<b.x()<<","<<b.y()<<","<<b.z()<<","<<Pb(0,0)<<","<<Pb(1,1)<<","<<Pb(2,2)<<"\n";}
   auto vel=s->_imu->vel();std::cout<<"S "<<frame<<" "<<t<<" "<<p.x()<<" "<<p.y()<<" "<<p.z()<<" "<<q.x()<<" "<<q.y()<<" "<<q.z()<<" "<<q.w()<<" "<<vel.x()<<" "<<vel.y()<<" "<<vel.z();
   if(live_input){for(int row=0;row<15;row++)for(int col=0;col<15;col++)std::cout<<" "<<P(row,col);}
   std::cout<<std::endl;if(feature_log)flog.flush();continue;
  }
  if(cmd=="G"){
   double src;int n;z>>src>>n;
   h23::GeoStats before=geo.stats;
   for(int j=0;j<n;j++){size_t id;double u,v;Eigen::Vector3d pm;z>>id>>u>>v>>pm.x()>>pm.y()>>pm.z();
    if(!fuse||!s->_clones_IMU.count(src))continue;Eigen::Vector2d uv((u-cx)/fx,(v-cy)/fy);geo.seen(id,src);
    if(geo.is_landmark(id)){int okb=geo.bearing(id,src,uv,sigma_n);int okp=geo.repeat_position?int(geo.geographic(id,pm,Rg)):0;frow('G',src,id,u,v,"geo_obs_bearing",okb);frow('G',src,id,u,v,"geo_obs_position",okp);}   // 갱신 결정 2: l-th position measurement
    else{int oki=geo.observe_pending(id,src,uv,true,pm,Rg,sigma_n);frow('G',src,id,u,v,"geo_obs_pending",oki);}}
   const auto& st=geo.stats;
   std::cout<<"A "<<st.initialized-before.initialized<<" "<<st.bearing_ok-before.bearing_ok<<" "<<st.position_ok-before.position_ok<<" "<<st.bearing_rejected-before.bearing_rejected<<" "<<st.position_rejected-before.position_rejected<<" "<<st.init_rejected-before.init_rejected<<" "<<geo.landmarks()<<" "<<geo.pending_count()<<std::endl;if(feature_log)flog.flush();continue;
  }
  if(cmd=="B"){
   double t;int n;z>>t>>n;int b=0,rej=0;
   for(int j=0;j<n;j++){size_t id;double u,v;z>>id>>u>>v;if(!fuse||!s->_clones_IMU.count(t)||!geo.is_landmark(id))continue;
    if(geo.bearing(id,t,Eigen::Vector2d((u-cx)/fx,(v-cy)/fy),sigma_n)){b++;frow('B',t,id,u,v,"geo_link_bearing",1);}else{rej++;frow('B',t,id,u,v,"geo_link_bearing",0);}}
   total_link+=b;std::cout<<"A 0 "<<b<<" "<<rej<<std::endl;if(feature_log)flog.flush();continue;
  }
  if(cmd=="K"){
   double kt,pt;int n;z>>kt>>pt>>n;std::set<size_t> current;
   bool have_k=s->_clones_IMU.count(kt),have_p=s->_clones_IMU.count(pt);
   h23::GeoStats before=geo.stats;size_t msckf_links=0;
   if(fuse&&have_k)geo.manage(pt);   // 갱신 결정 6: tracks not seen at the previous keyframe are lost
   for(int j=0;j<n;j++){size_t id;double u,v,pu,pv;int isnew,isgeo;z>>id>>u>>v>>pu>>pv>>isnew>>isgeo;if(!have_k)continue;
    if(fuse&&(isgeo||geo.is_landmark(id)||geo.is_pending(id))){
     geo.seen(id,kt);Eigen::Vector2d uv((u-cx)/fx,(v-cy)/fy);
     if(geo.is_landmark(id)){int okb=geo.bearing(id,kt,uv,sigma_n);frow('K',kt,id,u,v,"geo_kf_bearing",okb);}
     else{int oki=geo.observe_pending(id,kt,uv,false,Eigen::Vector3d::Zero(),Rg,sigma_n);frow('K',kt,id,u,v,"geo_kf_pending",oki);}
     continue;}   // 갱신 결정 3: a map-track observation is never also an MSCKF feature
    if(msckf_links>=sp_link_cap)continue;msckf_links++;
    if(isnew&&have_p)observe(live_sp,id,pt,pu,pv);observe(live_sp,id,kt,u,v);current.insert(id);frow('K',kt,id,u,v,"sp_link",1);}
   std::vector<std::shared_ptr<ov_core::Feature>> ready;
   for(auto it=live_sp.begin();it!=live_sp.end();){auto f=it->second;bool lost=!current.count(it->first);
    if(lost||f->timestamps[0].size()>=3){if(f->timestamps[0].size()>=msckf_min_obs)ready.push_back(f);it=live_sp.erase(it);}else ++it;}
   std::vector<std::shared_ptr<ov_core::Feature>> handed=feature_log?ready:std::vector<std::shared_ptr<ov_core::Feature>>();
   double k0=now_s();if(!ready.empty()){msckf_sp.update(s,ready);total_sp+=ready.size();}t_k+=now_s()-k0;
   if(feature_log){std::set<size_t> used;for(const auto& f:ready)used.insert(f->featid);for(const auto& f:handed)flast('K',f,f->featid,"sp_msckf",used.count(f->featid)>0);}
   const auto& st=geo.stats;
   std::cout<<"A "<<st.bearing_ok-before.bearing_ok<<" "<<st.bearing_rejected-before.bearing_rejected<<" "<<ready.size()<<" "<<st.retired_lost-before.retired_lost<<" "<<st.retired_failed-before.retired_failed
    <<" "<<klt_slam.size()<<" "<<slam_promoted<<" "<<slam_init_failed<<" "<<slam_updated<<" "<<slam_rejected<<" "<<slam_marg_lost<<" "<<slam_marg_failed<<" "<<total_msckf<<" "<<total_msckf_passed<<std::endl;if(feature_log)flog.flush();continue;
  }
  std::cerr<<"unknown command "<<cmd<<"\n";return 14;
 }
 const auto& st=geo.stats;
 std::cout<<"DONE mode="<<(fuse?"geo":"vio")<<" geographic_initialized="<<st.initialized<<" geographic_bearing="<<st.bearing_ok<<" geographic_position="<<st.position_ok
  <<" bearing_rejected="<<st.bearing_rejected<<" position_rejected="<<st.position_rejected<<" init_rejected="<<st.init_rejected<<" init_waiting_cap="<<st.init_waiting_cap
  <<" retired_lost="<<st.retired_lost<<" retired_failed="<<st.retired_failed<<" pending_dropped="<<st.pending_dropped<<" depth_rejected="<<st.depth_rejected
  <<" keyframe_links="<<total_link<<" msckf_features="<<total_msckf<<" msckf_features_passed="<<total_msckf_passed<<" superpoint_features="<<total_sp<<" bootstrap_landmarks="<<bootstrap_landmarks<<" landmark_cap="<<landmark_cap<<" min_obs="<<min_obs
  <<" msckf_min_obs="<<msckf_min_obs<<" msckf_cap="<<msckf_cap<<" slam_cap="<<slam_cap<<" slam_delay_s="<<slam_delay<<" slam_in_update="<<slam_in_update<<" slam_features="<<klt_slam.size()<<" slam_promoted="<<slam_promoted<<" slam_init_failed="<<slam_init_failed
  <<" slam_updated="<<slam_updated<<" slam_rejected="<<slam_rejected<<" slam_marg_lost="<<slam_marg_lost<<" slam_marg_failed="<<slam_marg_failed<<" seconds_slam="<<t_slam
  <<" seconds_propagate_clone="<<t_prop<<" seconds_msckf="<<t_msckf<<" seconds_output="<<t_out<<" seconds_superpoint_update="<<t_k
  <<" map_bias="<<(map_bias_text.empty()?"off":map_bias_text)<<" map_sigma_scale="<<map_sigma_scale<<" map_repeat="<<(geo.repeat_position?1:0)<<std::endl;return 0;
}
