#!/bin/bash
# gate table of clprefill/src -> work/gen/hsaco_gates.inc
cd /srv/dev/projects/ds41-iq1m/clprefill/work; mkdir -p gen
(echo 'cmake_minimum_required(VERSION 3.20)'; sed -n 26,57p ../src/CMakeLists.txt | sed 's#${CMAKE_CURRENT_SOURCE_DIR}#/srv/dev/projects/ds41-iq1m/clprefill/src#; s#${CMAKE_BINARY_DIR}/generated#/srv/dev/projects/ds41-iq1m/clprefill/work/gen#; /^set_property/d') > gen/gen.cmake
cmake -P gen/gen.cmake; grep -c vj_ gen/hsaco_gates.inc
