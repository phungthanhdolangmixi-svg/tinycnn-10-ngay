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
  reg [1:0]         dem;
  reg signed [31:0] lon_nhat;
  always @(posedge clk) begin
    done <= 0;
    if (rst) begin
      dem <= 0; lop <= 0; lon_nhat <= 0;
    end else if (in_valid) begin
      if (dem == 0 || in_data > lon_nhat) begin
        lon_nhat <= in_data;
        lop      <= dem;
      end
      dem  <= (dem == C - 1) ? 2'd0 : dem + 2'd1;
      done <= (dem == C - 1);
    end
  end
endmodule
