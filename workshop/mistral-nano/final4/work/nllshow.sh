cd /srv/dev-bulk/builds/m5n/final4/work/nll
for k in notes learn code doc; do echo "$k"; ../nll_bin W.f32 $k.ids $k"_c1.f32" $k"_c4.f32" $k"_c32.f32"; done
