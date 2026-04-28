#pragma once

#include "../sim.hpp"
#include "../kinematics/bicycle_model.hpp"

namespace madsimple {

class Engine;

inline void movementSystem(Engine &,
                            Action          &action,
                            Position        &pos,
                            Velocity        &vel,
                            Heading         &heading,
                            AngularVelocity &ang_vel,
                            BicycleModelState &model_state)
{
    kinematics::stepBicycleModel(action, pos, vel, heading, ang_vel, model_state);
}

}
