// NGAY 9 - GAP: cong N vi tri cua moi kenh (phep chia N da nam trong scale cua FC)
module gap #(
  parameter N = 10
)(
  input  wire               clk,
  input  wire               rst,
  input  wire               in_valid,
  input  wire signed [7:0]  in_data,
  output reg                out_valid,
  output reg  signed [11:0] out_data   // 8 + ceil(log2(10)) = 12 bit
);
  // TODO: cong don N so co dau (dem 0..N-1); so cuoi cung thi xuat tong va bat out_valid 1 chu ky
endmodule
