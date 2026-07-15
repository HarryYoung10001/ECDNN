# Extra Validation

These checks were run with temporary harnesses under `/tmp`, without modifying the submitted source interfaces.

```text
Strassen 3x5 * 5x4 max_rel=0 [PASS]
Strassen 17x31 * 31x9 max_rel=0 [PASS]
Winograd C_in=1 C_out=1 H=4 W=4 max_err=2.38419e-07 [PASS]
Winograd C_in=2 C_out=2 H=5 W=5 max_err=4.76837e-07 [PASS]
```
