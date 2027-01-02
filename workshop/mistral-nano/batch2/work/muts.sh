cd /srv/dev-bulk/builds/m5n/batch2/work
sh mut.sh none vj_m5n_wide.hip 'g / items / 12u' 'g / items / 12u'
sh mut.sh tie vj_m5n_router_fast.hiph 'i = 7u - j;' 'i = j;'
sh mut.sh sum vj_m5n_router_fast.hiph 'sum += rs;' 'if (k < 9u) sum += rs;'
sh mut.sh local vj_m5n_gemv_m_body.hiph 'r1, p * W + W + wave' 'r1, p * W + 4u + wave'
sh mut.sh sq vj_m5n_wide.hip 'total += lds.sq[t][w]' 'total += lds.sq[0][w]'
sh mut.sh tile vj_m5n_wide.hip 'ar_cells<E>(ar, 0u, v)' 'ar_cells<E>(ar, 1u, v)'
sh mut.sh piece vj_m5n_wide.hip 'g / items % 12u' 'g / items % 11u'
