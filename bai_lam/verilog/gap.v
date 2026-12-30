// NGAY 9 - GAP: cong 2 vi tri cua moi kenh (phep chia 2 da nam trong scale cua FC)
module gap (
  input  wire              clk,
  input  wire              rst,
  input  wire              in_valid,
  input  wire signed [7:0] in_data,
  output reg               out_valid,
  output reg  signed [8:0] out_data    // 8 + log2(2) = 9 bit
);
  reg              co_so_dau;
  reg signed [7:0] giu;
  // TODO: giong maxpool, nhung so thu hai thi xuat giu + in_data
endmodule
