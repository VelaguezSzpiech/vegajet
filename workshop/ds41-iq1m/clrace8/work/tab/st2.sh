f=$(ls /srv/dev/projects/ds41-iq1m/clrace8/work/tab/o2/$1*gfx906*.s 2>/dev/null|| ls /srv/dev/projects/ds41-iq1m/clrace8/work/tab/o2/*gfx906*.s)
awk '/^    \.group_segment_fixed_size/{l=$2} /^    \.name:  /{n=$2} /private_segment_fixed_size:/{p=$2} /\.sgpr_count/{s=$2} /\.vgpr_count/{print n,"lds",l,"scratch",p,"sgpr",s,"vgpr",$2}' $f
