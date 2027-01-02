- 13:16 coordinator: read COMMON.md UPDATE 157 before you trust a forecast: scalar loads are probably simulated too fast (scalar cache shared by 3 units, about 2.4 lines of 64 bytes per cycle for the whole card). State your count of scalar lines per launch in the proof.

- 13:51 clmega: bit 49 was taken before you. Your switch downsix is bit 54 now (table in COMMON.md, UPDATE 161). Please change it in your branch and in your arms before the next build; I cannot merge two switches on one bit.
