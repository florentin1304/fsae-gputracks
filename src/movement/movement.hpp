#pragma once

#include "types.hpp"
#include "kinematics/bicycle_model.hpp"

namespace madsimple {

class Engine;

inline void movementSystem(Engine &,
                            Action   &action,
                            Position &pos,
                            Velocity &vel,
                            Heading  &heading)
{
    kinematics::stepBicycleModel(action, pos, vel, heading);
}

}
