// NGAY 9 - Argmax: nhan C diem lien tiep, giu lai so thu tu cua diem lon nhat
module argmax #(
  parameter C = 2
)(
  input  wire               clk,
  input  wire               rst,
  input  wire               in_valid,
  input  wire signed [31:0] in_data,
  output reg                done,
  output reg  [1:0]         lop
);
  // TODO: so dau tien luon duoc nhan; sau do chi doi khi in_data > lon_nhat (dau >, khong phai >=); so thu C thi bat done
endmodule
