#!/bin/bash
# puts the tested object into the run folder
set -e; O=/srv/dev-bulk/builds/hy41/core; cd $O; cp acc1-evidence/new.o obj/hy41_engine.o
nice g++ -o hy41_engine.new $(ls obj/*.o | grep -v flow_probe) -lpthread -ldl; mv hy41_engine.new hy41_engine; sha256sum hy41_engine
