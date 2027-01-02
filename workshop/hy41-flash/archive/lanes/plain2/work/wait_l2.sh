# until the engine and the gap probe are built, at most 50 minutes
for i in $(seq 300); do grep -q "engine built\|rror" l2test-engine.log && grep -q "PASS\|FAIL\|rror" gap_build.log && break; sleep 10; done; cat l2test-engine.log gap_build.log | tail -12
