// NGAY 8 - Bo may Conv1D nhieu kenh: 1 phep nhan-cong moi chu ky
// Dung lai cho ca 3 tang: Conv1 (32,5,2,4), Conv2 (14,5,4,8), FC (10,10,1,2 voi K = L_IN)
module conv1d #(
  parameter L_IN = 32,                // so diem vao cua moi kenh
  parameter K    = 5,                 // do dai kernel
  parameter CIN  = 2,                 // so kenh vao
  parameter COUT = 4,                 // so kenh ra
  parameter X_W  = 8,                 // so bit cua x
  parameter RELU = 1                  // 1: co ReLU o dau ra
)(
  input  wire                  clk,
  input  wire                  rst,
  input  wire                  start,
  output wire [6:0]            x_addr,
  input  wire signed [X_W-1:0] x_data,
  output wire [7:0]            w_addr,
  input  wire signed [7:0]     w_data,
  output wire [3:0]            b_addr,
  input  wire signed [31:0]    b_data,
  output reg                   out_valid,
  output reg  signed [31:0]    out_data
);
  localparam LOUT = L_IN - K + 1;
  reg       busy;
  reg [3:0] o;                        // 4 bo dem = 4 vong lap long nhau
  reg [5:0] i;
  reg [2:0] c;
  reg [3:0] k;
  reg signed [31:0] acc;

  // TODO: dia chi x[c*L_IN + i + k], w[(o*CIN + c)*K + k], b[o]; tong = (c==0 && k==0 ? bias : acc) + x*w

  // TODO: FSM: nghi -> co start thi busy; moi chu ky 1 MAC; k het -> tang c; c het -> xuat 1 ket qua, tang i; i het -> tang o; o het -> nghi
endmodule
