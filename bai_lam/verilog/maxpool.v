// NGAY 8 - MaxPool cua so 2, buoc 2, nhan du lieu theo dong
module maxpool (
  input  wire               clk,
  input  wire               rst,
  input  wire               in_valid,
  input  wire signed [31:0] in_data,
  output reg                out_valid,
  output reg  signed [31:0] out_data
);
  reg               co_so_dau;        // 1: da giu so thu nhat cua cap
  reg signed [31:0] giu;
  // TODO: so le: giu lai; so chan: xuat max(giu, in_data)
endmodule
