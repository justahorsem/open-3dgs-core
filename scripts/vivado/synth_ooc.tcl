# open-3dgs-core : out-of-context synthesis + place & route (M3)
#
#   vivado -mode batch -source scripts/vivado/synth_ooc.tcl \
#          -tclargs [part] [KEY_BITS] [CAP] [LANES] [TSKIP]
#
# Default part: xck26-sfvc784-2LV-c (Kria K26 SOM on the KV260 board, ZU5EV-class fabric).
# The core has very wide stream / pixel / counter ports, so it is implemented
# out of context (no I/O buffers); results are written to build/vivado/.
set part     [expr {[llength $argv] > 0 ? [lindex $argv 0] : "xck26-sfvc784-2LV-c"}]
set key_bits [expr {[llength $argv] > 1 ? [lindex $argv 1] : 24}]
set cap      [expr {[llength $argv] > 2 ? [lindex $argv 2] : 2048}]
set lanes    [expr {[llength $argv] > 3 ? [lindex $argv 3] : 2}]
set tskip    [expr {[llength $argv] > 4 ? [lindex $argv 4] : 0}]

set root [file normalize [file join [file dirname [info script]] .. ..]]
set out  [file join $root build vivado "${part}_k${key_bits}_c${cap}_l${lanes}"]
file mkdir $out

read_verilog -sv [list \
  $root/rtl/o3dgs_pkg.sv $root/rtl/o3dgs_bank.sv $root/rtl/o3dgs_loader.sv \
  $root/rtl/o3dgs_sorter.sv $root/rtl/o3dgs_pe.sv $root/rtl/o3dgs_raster.sv $root/rtl/o3dgs_top.sv]
set_property include_dirs [list $root/rtl] [current_fileset]
read_xdc -mode out_of_context $root/scripts/vivado/o3dgs.xdc

synth_design -top o3dgs_top -part $part -mode out_of_context \
  -generic KEY_BITS=$key_bits -generic CAP=$cap -generic LANES=$lanes -generic TSKIP=$tskip \
  -flatten_hierarchy rebuilt -retiming
report_utilization -hierarchical -hierarchical_depth 3 -file $out/util_synth_hier.rpt
report_utilization -file $out/util_synth.rpt
report_timing_summary -file $out/timing_synth.rpt

opt_design
place_design -directive ExtraTimingOpt
phys_opt_design -directive AggressiveExplore
route_design -directive Explore
report_utilization -file $out/util_impl.rpt
report_timing_summary -max_paths 20 -file $out/timing_impl.rpt
report_design_analysis -logic_level_distribution -file $out/logic_levels.rpt
write_checkpoint -force $out/o3dgs_top_routed.dcp

# group failing setup paths by (start cell -> end cell) with bus/instance indices removed
if {[catch {
set fails [get_timing_paths -setup -max_paths 50000 -nworst 1 -slack_lesser_than 0]
array set gcnt {}
array set gwst {}
foreach tp $fails {
  set sp [get_property STARTPOINT_PIN $tp]
  set ep [get_property ENDPOINT_PIN $tp]
  catch { set sp [get_property NAME [get_cells -quiet -of_objects $sp]] }
  catch { set ep [get_property NAME [get_cells -quiet -of_objects $ep]] }
  regsub -all {\[[0-9]+\]} $sp {[]} sp
  regsub -all {\[[0-9]+\]} $ep {[]} ep
  regsub -all {_reg(_[0-9]+)*} $sp {_reg} sp
  regsub -all {_reg(_[0-9]+)*} $ep {_reg} ep
  set k "$sp  ->  $ep"
  set sl [get_property SLACK $tp]
  if {[info exists gcnt($k)]} { incr gcnt($k); if {$sl < $gwst($k)} { set gwst($k) $sl } } else { set gcnt($k) 1; set gwst($k) $sl }
}
set fh [open $out/timing_groups.txt w]
puts $fh "failing endpoints analysed: [llength $fails]"
set rows {}
foreach k [array names gcnt] { lappend rows [list $gwst($k) $gcnt($k) $k] }
foreach r [lsort -real -index 0 $rows] {
  puts $fh [format "%8.3f ns  %6d  %s" [lindex $r 0] [lindex $r 1] [lindex $r 2]]
}
close $fh
} err]} { puts "WARNING: timing grouping failed: $err" }

set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "RESULT part=$part KEY_BITS=$key_bits CAP=$cap LANES=$lanes WNS=$wns ns (target 5.000 ns / 200 MHz)"
