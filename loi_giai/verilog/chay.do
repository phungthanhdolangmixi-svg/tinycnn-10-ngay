# Chay mot testbench trong ModelSim. Trong cua so Transcript:
#   cd C:/duong_dan/bai_lam/verilog
#   do chay.do tb_mac
switch $1 {
  tb_mac        { set nguon {mac.v} }
  tb_mo_hinh    { set nguon {} }
  tb_khoi       { set nguon {conv1d.v maxpool.v requant.v} }
  tb_gap_argmax { set nguon {gap.v argmax.v} }
  tb_tinycnn    { set nguon {tinycnn.v conv1d.v maxpool.v requant.v gap.v argmax.v} }
}
if {![file exists work]} { vlib work }
eval vlog $nguon $1.v
vsim -voptargs=+acc work.$1
if {$1 != "tb_mo_hinh"} { add wave -radix decimal sim:/$1/* }
run -all
