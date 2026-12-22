// Two-axis nadir camera gimbal for the REGAIN S500 vehicle.
//
// Every physics step this system drives the roll (outer, body X) and pitch
// (inner, body Y) joints of the camera mount. With stabilisation enabled it
// cancels the base link roll and pitch so the camera stays level
// (yaw-following). Disabled, it holds both joints at zero, which is the rigidly
// mounted camera used in every REGAIN flight.
//
// Enable with the environment variable named by <enable_env> (default
// REGAIN_CAMERA_GIMBAL) set to "1" in the Gazebo server process.

#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include <gz/common/Console.hh>
#include <gz/math/Pose3.hh>
#include <gz/plugin/Register.hh>
#include <gz/sim/Entity.hh>
#include <gz/sim/EntityComponentManager.hh>
#include <gz/sim/EventManager.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/JointPositionReset.hh>
#include <gz/sim/components/JointVelocityReset.hh>
#include <sdf/Element.hh>

namespace regain
{

class NadirGimbal : public gz::sim::System,
                    public gz::sim::ISystemConfigure,
                    public gz::sim::ISystemPreUpdate
{
public:
  void Configure(const gz::sim::Entity &_entity,
                 const std::shared_ptr<const sdf::Element> &_sdf,
                 gz::sim::EntityComponentManager &_ecm,
                 gz::sim::EventManager & /*_eventMgr*/) override
  {
    this->model = gz::sim::Model(_entity);
    if (!this->model.Valid(_ecm))
    {
      gzerr << "[NadirGimbal] plugin must be attached to a model\n";
      return;
    }
    const std::string baseName =
        _sdf->Get<std::string>("base_link", "base_link").first;
    const std::string rollName =
        _sdf->Get<std::string>("roll_joint", "gimbal_roll_joint").first;
    const std::string pitchName =
        _sdf->Get<std::string>("pitch_joint", "gimbal_pitch_joint").first;
    this->enableEnv =
        _sdf->Get<std::string>("enable_env", "REGAIN_CAMERA_GIMBAL").first;

    this->baseLink = this->model.LinkByName(_ecm, baseName);
    this->rollJoint = this->model.JointByName(_ecm, rollName);
    this->pitchJoint = this->model.JointByName(_ecm, pitchName);
    if (this->baseLink == gz::sim::kNullEntity ||
        this->rollJoint == gz::sim::kNullEntity ||
        this->pitchJoint == gz::sim::kNullEntity)
    {
      gzerr << "[NadirGimbal] model " << this->model.Name(_ecm)
            << " is missing link/joints (" << baseName << ", " << rollName
            << ", " << pitchName << ")\n";
      return;
    }
    const char *value = std::getenv(this->enableEnv.c_str());
    this->enabled = value != nullptr && std::string(value) == "1";
    this->valid = true;
    gzmsg << "[NadirGimbal] model=" << this->model.Name(_ecm)
          << " stabilisation=" << (this->enabled ? "enabled" : "locked_at_zero")
          << " (" << this->enableEnv << "=" << (value ? value : "unset") << ")\n";
  }

  void PreUpdate(const gz::sim::UpdateInfo &_info,
                 gz::sim::EntityComponentManager &_ecm) override
  {
    if (!this->valid || _info.paused)
    {
      return;
    }
    double roll = 0.0;
    double pitch = 0.0;
    if (this->enabled)
    {
      // ZYX Euler: R_body = Rz(yaw) * Ry(pitch) * Rx(roll).  With the outer
      // joint about body X and the inner joint about the roll link Y,
      // R_cam = R_body * Rx(-roll) * Ry(-pitch) = Rz(yaw), i.e. level.
      const gz::math::Pose3d pose = gz::sim::worldPose(this->baseLink, _ecm);
      roll = pose.Rot().Roll();
      pitch = pose.Rot().Pitch();
    }
    this->Drive(_ecm, this->rollJoint, -roll);
    this->Drive(_ecm, this->pitchJoint, -pitch);
  }

private:
  static void Drive(gz::sim::EntityComponentManager &_ecm,
                    const gz::sim::Entity _joint, const double _target)
  {
    using gz::sim::components::JointPositionReset;
    using gz::sim::components::JointVelocityReset;
    // Physics consumes and removes the reset components each step, so they
    // are re-created every PreUpdate.  Velocity is also zeroed so no residual
    // joint rate accumulates between kinematic resets.
    auto *position = _ecm.Component<JointPositionReset>(_joint);
    if (position == nullptr)
    {
      _ecm.CreateComponent(_joint, JointPositionReset({_target}));
    }
    else
    {
      position->Data() = {_target};
      _ecm.SetChanged(_joint, JointPositionReset::typeId,
                      gz::sim::ComponentState::OneTimeChange);
    }
    auto *velocity = _ecm.Component<JointVelocityReset>(_joint);
    if (velocity == nullptr)
    {
      _ecm.CreateComponent(_joint, JointVelocityReset({0.0}));
    }
    else
    {
      velocity->Data() = {0.0};
      _ecm.SetChanged(_joint, JointVelocityReset::typeId,
                      gz::sim::ComponentState::OneTimeChange);
    }
  }

  gz::sim::Model model{gz::sim::kNullEntity};
  gz::sim::Entity baseLink{gz::sim::kNullEntity};
  gz::sim::Entity rollJoint{gz::sim::kNullEntity};
  gz::sim::Entity pitchJoint{gz::sim::kNullEntity};
  std::string enableEnv;
  bool enabled{false};
  bool valid{false};
};

}  // namespace regain

GZ_ADD_PLUGIN(regain::NadirGimbal,
              gz::sim::System,
              regain::NadirGimbal::ISystemConfigure,
              regain::NadirGimbal::ISystemPreUpdate)
GZ_ADD_PLUGIN_ALIAS(regain::NadirGimbal, "regain::NadirGimbal")
