@echo off
rem open-3dgs-core: out-of-context synthesis + implementation with Vivado (M3)
rem Edit VIVADO below if Vivado is installed elsewhere. Reports: build\vivado\
set VIVADO=E:\Xilinx\Vivado\2020.2\bin\vivado.bat
cd /d "%~dp0"
if not exist build\vivado mkdir build\vivado
call "%VIVADO%" -mode batch -nojournal -log build\vivado\vivado.log -source scripts\vivado\synth_ooc.tcl -tclargs xczu5ev-sfvc784-1-e 24 2048 2 0
echo.
echo Done. See build\vivado\vivado.log and the report folder under build\vivado\
pause
