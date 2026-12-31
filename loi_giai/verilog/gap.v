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
  reg [3:0]          dem;
  reg signed [11:0]  acc;
  wire signed [11:0] tong = ((dem == 0) ? 12'sd0 : acc) + in_data;
  always @(posedge clk) begin
    out_valid <= 0;
    if (rst) begin
      dem <= 0; acc <= 0; out_data <= 0;
    end else if (in_valid) begin
      acc <= tong;
      if (dem != N - 1) begin
        dem <= dem + 1;
      end else begin
        dem       <= 0;
        out_valid <= 1;
        out_data  <= tong;
      end
    end
  end
endmodule
