cmake_minimum_required(VERSION 3.16)
project(tellus CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Eigen3 3.4 REQUIRED NO_MODULE)
find_package(OpenMP)

add_executable(tellus src/main.cpp src/world.cpp src/team.cpp src/solver.cpp src/coarse.cpp)
target_compile_options(tellus PRIVATE -march=native)
target_compile_definitions(tellus PRIVATE EIGEN_DONT_PARALLELIZE)   # the robots run in parallel instead
target_link_libraries(tellus Eigen3::Eigen)
if(OpenMP_CXX_FOUND)
  target_link_libraries(tellus OpenMP::OpenMP_CXX)
endif()
