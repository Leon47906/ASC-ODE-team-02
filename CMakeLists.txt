cmake_minimum_required(VERSION 3.20)
project(ASC_ode)

set (CMAKE_CXX_STANDARD 20)

include_directories(src nanoblas/src)

add_subdirectory (nanoblas)

<<<<<<< HEAD
find_package(Catch2 3 REQUIRED)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
=======
add_subdirectory (mechsystem)
>>>>>>> origin/Newmark

add_executable (test_ode demos/test_ode.cpp)
target_link_libraries (test_ode PUBLIC nanoblas)

add_executable (demo_autodiff demos/demo_autodiff.cpp)
target_link_libraries (demo_autodiff PUBLIC nanoblas)

add_executable (test_rc_circuit demos/test_rc_circuit.cpp)
target_link_libraries(test_rc_circuit PUBLIC nanoblas)

add_executable(demo_legendre_2derivatives demos/demo_legendre_2derivatives.cpp)
target_link_libraries(demo_legendre_2derivatives PUBLIC nanoblas)

add_executable(demo_pendulum demos/demo_pendulum.cpp)
target_link_libraries(demo_pendulum PUBLIC nanoblas)

add_executable(demo_vanderpol demos/demo_vanderpol.cpp)
target_link_libraries(demo_vanderpol PUBLIC nanoblas)

add_executable(demo_arenstorf demos/demo_arenstorf.cpp)
target_link_libraries(demo_arenstorf PUBLIC nanoblas)

add_executable(demo_chem demos/demo_chem.cpp)
target_link_libraries(demo_chem PUBLIC nanoblas)

add_executable (test_convergence demos/mass_spring_convergence.cpp)
target_link_libraries (test_convergence PUBLIC nanoblas Catch2::Catch2WithMain)

add_executable(test_autodiff_manual demos/test_autodiff_manual.cpp)

add_executable(test_autodiff demos/test_autodiff.cpp)
target_link_libraries(test_autodiff PUBLIC nanoblas Catch2::Catch2WithMain)

add_executable(test_butcher_tableau demos/test_butcher_tableaus.cpp)
target_link_libraries(test_butcher_tableau PUBLIC nanoblas Catch2::Catch2WithMain)

add_executable(test_gauss_legendre ./demos/test_gauss_legendre.cpp)
target_link_libraries(test_gauss_legendre PUBLIC nanoblas Catch2::Catch2WithMain)
