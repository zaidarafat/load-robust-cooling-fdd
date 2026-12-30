@echo off
rem Paper 3: rerun RQ2-RQ4, robustness and limited history with the DT23 response model
cd /d "%~dp0"
set P3_RESPONSE=dt23
echo [1/6] 33_load_rq2 (RQ2, RQ3)
python 33_load_rq2.py || goto :err
echo [2/6] 33_load_rq2 --swap
python 33_load_rq2.py --swap || goto :err
echo [3/6] 40_limited_history
python 40_limited_history.py || goto :err
echo [4/6] 35_load_aware
python 35_load_aware.py || goto :err
echo [5/6] 34_rq4_generators
python 34_rq4_generators.py || goto :err
echo [6/6] 36_bootstrap
python 36_bootstrap.py || goto :err
echo ALL DONE
pause
exit /b 0
:err
echo FAILED - send the last lines above
pause
