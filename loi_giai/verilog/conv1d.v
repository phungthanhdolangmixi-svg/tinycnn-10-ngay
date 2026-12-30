// NGAY 8 - Bo may Conv1D: 1 phep nhan-cong moi chu ky
// Dung lai cho ca 3 tang: Conv1 (8,3,1), Conv2 (3,2,3), FC (3,3,4 voi K = L_IN)
module conv1d #(
  parameter L_IN = 8,                 // so diem vao
  parameter K    = 3,                 // do dai kernel
  parameter COUT = 1,                 // so kenh ra
  parameter X_W  = 8,                 // so bit cua x
  parameter RELU = 1                  // 1: co ReLU o dau ra
)(
  input  wire                  clk,
  input  wire                  rst,
  input  wire                  start,
  output wire [3:0]            x_addr,
  input  wire signed [X_W-1:0] x_data,
  output wire [3:0]            w_addr,
  input  wire signed [7:0]     w_data,
  output wire [1:0]            b_addr,
  input  wire signed [31:0]    b_data,
  output reg                   out_valid,
  output reg  signed [31:0]    out_data
);
  localparam LOUT = L_IN - K + 1;
  reg       busy;
  reg [3:0] o, i, k;                  // 3 bo dem = 3 vong lap long nhau
  reg signed [31:0] acc;

  assign x_addr = i + k;
  assign w_addr = o * K + k;
  assign b_addr = o[1:0];
  wire signed [X_W+7:0] tich = x_data * w_data;
  wire signed [31:0]    nen  = (k == 0) ? b_data : acc;
  wire signed [31:0]    tong = nen + tich;

  always @(posedge clk) begin
    out_valid <= 0;
    if (rst) begin
      busy <= 0; o <= 0; i <= 0; k <= 0; acc <= 0; out_data <= 0;
    end else if (!busy) begin
      if (start) begin
        busy <= 1; o <= 0; i <= 0; k <= 0;
      end
    end else begin
      acc <= tong;
      if (k != K - 1) begin
        k <= k + 1;
      end else begin
        k         <= 0;
        out_valid <= 1;
        out_data  <= (RELU && tong < 0) ? 32'sd0 : tong;
        if (i != LOUT - 1) begin
          i <= i + 1;
        end else begin
          i <= 0;
          if (o != COUT - 1) o <= o + 1;
          else               busy <= 0;
        end
      end
    end
  end
endmodule
