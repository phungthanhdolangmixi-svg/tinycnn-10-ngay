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

  // TODO: dia chi: x[i+k], w[o*K+k], b[o]; tong = (k==0 ? bias : acc) + x*w

  // TODO: FSM: nghi -> khi start thi busy; moi chu ky 1 MAC; k het -> xuat 1 ket qua, tang i; i het -> tang o; o het -> nghi
endmodule
