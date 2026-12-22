#pragma once
#include "geo_update_v2.h"
#include <fstream>
namespace h23 {
inline int import_joint_landmarks(std::shared_ptr<ov_msckf::State> s,const std::string& dir){
 std::ifstream points(dir+"/joint_landmarks.txt");if(!points)return 0;
 int n;points>>n;if(n<1||n>500)throw std::runtime_error("joint landmark count");
 std::vector<size_t> ids(n);std::vector<Eigen::Vector3d> xyz(n);for(int i=0;i<n;i++)points>>ids[i]>>xyz[i].x()>>xyz[i].y()>>xyz[i].z();if(!points)throw std::runtime_error("joint landmark format");
 std::ifstream cov(dir+"/joint_covariance.txt");Eigen::MatrixXd target(15+3*n,15+3*n);for(int i=0;i<target.rows();i++)for(int j=0;j<target.cols();j++)cov>>target(i,j);if(!cov||!target.allFinite())throw std::runtime_error("joint covariance format");
 std::vector<std::shared_ptr<ov_type::Type>> order={s->_imu};
 for(int i=0;i<n;i++){
  int k=15+3*i;auto A=ov_msckf::StateHelper::get_marginal_covariance(s,order);Eigen::MatrixXd C=target.block(k,0,3,k);Eigen::MatrixXd X=A.ldlt().solve(C.transpose()).transpose();Eigen::Matrix3d Q=target.block<3,3>(k,k)-X*C.transpose();Q=(Q+Q.transpose()).eval()*.5;
  Eigen::LLT<Eigen::Matrix3d> chol(Q);if(chol.info()!=Eigen::Success)throw std::runtime_error("joint conditional covariance not SPD");Eigen::Matrix3d W=chol.matrixL().solve(Eigen::Matrix3d::Identity());
  auto f=std::make_shared<ov_type::Landmark>(3);f->_featid=ids[i];f->_feat_representation=ov_type::LandmarkRepresentation::GLOBAL_3D;f->set_value(xyz[i]);f->set_fej(xyz[i]);
  ov_msckf::StateHelper::initialize_invertible(s,f,order,-W*X,W,Eigen::Matrix3d::Identity(),Eigen::Vector3d::Zero());s->_features_SLAM[ids[i]]=f;order.push_back(f);
 }
 auto actual=ov_msckf::StateHelper::get_marginal_covariance(s,order);double err=(actual-target).cwiseAbs().maxCoeff();std::cout<<"joint_import landmarks="<<n<<" covariance_max_error="<<err<<" state_landmark_cross_norm="<<target.block(0,15,15,3*n).norm()<<"\n";if(err>1e-7)throw std::runtime_error("joint covariance reconstruction failed");return n;
}
}
