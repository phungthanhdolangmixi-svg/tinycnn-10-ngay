// NGAY 9 - Argmax: nhan 4 diem lien tiep, giu lai diem lon nhat va so thu tu cua no
module argmax (
  input  wire               clk,
  input  wire               rst,
  input  wire               in_valid,
  input  wire signed [31:0] in_data,
  output reg                done,
  output reg  [1:0]         lop
);
  reg [1:0]         dem;
  reg signed [31:0] lon_nhat;
  // TODO: so dau tien (dem==0) luon duoc nhan; cac so sau chi nhan khi LON HON HAN; sau so thu 4 thi done
endmodule
