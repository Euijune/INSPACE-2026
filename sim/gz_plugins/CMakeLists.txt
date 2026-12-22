cmake_minimum_required(VERSION 3.16)
project(regain_gz_plugins CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Gazebo Harmonic (gz-sim 8), the runtime PX4 SITL connects to.
find_package(gz-sim8 REQUIRED)
find_package(gz-plugin2 REQUIRED COMPONENTS register)

add_library(NadirGimbalSystem SHARED nadir_gimbal/NadirGimbal.cc)
target_link_libraries(NadirGimbalSystem
  PRIVATE
    gz-sim8::gz-sim8
    gz-plugin2::register
)
