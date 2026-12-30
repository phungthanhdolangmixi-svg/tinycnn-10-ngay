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
  always @(posedge clk) begin
    out_valid <= 0;
    if (rst) begin
      co_so_dau <= 0; giu <= 0; out_data <= 0;
    end else if (in_valid) begin
      co_so_dau <= ~co_so_dau;
      if (!co_so_dau) begin
        giu <= in_data;
      end else begin
        out_valid <= 1;
        out_data  <= (giu > in_data) ? giu : in_data;
      end
    end
  end
endmodule
