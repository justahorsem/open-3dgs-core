# open-3dgs-core out-of-context timing constraint: 200 MHz core clock
create_clock -name clk -period 5.000 [get_ports clk]
# asynchronous reset input
set_false_path -from [get_ports rst_n]
