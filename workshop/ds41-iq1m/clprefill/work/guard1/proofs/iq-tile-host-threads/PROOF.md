# Four host threads for the router screen of the prompt tile
Work: 1,200 rows of 384 scores per layer, 1.56 ms on one thread, 0.40 ms on four. With 24 threads on the loaded machine
(load 24) it takes 1.6 to 4.6 ms on average and up to 34 ms, because the loop ends with its slowest thread.
In joint20 the router phase varied from 168 to 327 ms per prompt and the wall time followed it.
Every row calls the same screen_six; screen.log compares ids and weights of all rows byte by byte for every setting.
The gain depends on the load of the machine: on an idle one it is smaller, so the arms alternate within one load.
