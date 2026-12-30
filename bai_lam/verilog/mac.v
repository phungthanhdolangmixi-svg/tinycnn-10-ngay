// NGAY 7 - Bo nhan-cong (MAC) co thanh ghi tich luy
module mac (
  input  wire               clk,
  input  wire               xoa,     // 1: bat dau tong moi bang bias
  input  wire               cho,     // 1: chu ky nay co phep nhan
  input  wire signed [7:0]  x,
  input  wire signed [7:0]  w,
  input  wire signed [31:0] bias,
  output reg  signed [31:0] acc
);
  // TODO: tich 16 bit co dau; neu xoa thi acc <= bias, neu cho thi acc <= acc + tich
endmodule
