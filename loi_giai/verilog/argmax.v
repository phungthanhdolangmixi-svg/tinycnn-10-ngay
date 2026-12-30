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
  always @(posedge clk) begin
    done <= 0;
    if (rst) begin
      dem <= 0; lop <= 0; lon_nhat <= 0;
    end else if (in_valid) begin
      if (dem == 0 || in_data > lon_nhat) begin
        lon_nhat <= in_data;
        lop      <= dem;
      end
      dem  <= dem + 1;                 // 2 bit: 3 + 1 tu quay ve 0
      done <= (dem == 3);
    end
  end
endmodule
