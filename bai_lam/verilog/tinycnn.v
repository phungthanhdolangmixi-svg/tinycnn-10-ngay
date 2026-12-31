// NGAY 9 - TOP: noi cac khoi thanh mang hoan chinh
`include "hex/tham_so.vh"
module tinycnn (
  input  wire               clk,
  input  wire               rst,
  input  wire               x_we,       // host ghi 66 so: 0..31 nhip, 32..63 nhip tru nen, 64..65 RR
  input  wire [6:0]         x_waddr,
  input  wire signed [11:0] x_wdata,
  input  wire               start,
  output wire               done,
  output wire [1:0]         lop         // 0: khong V, 1: V
);
  // ---------- ROM tham so: nap tu file HEX cua Ngay 6 ----------
  reg signed [7:0]  w1 [0:39], w2 [0:159], w3 [0:19];
  reg signed [31:0] b1 [0:3], b2 [0:7], b3 [0:1];
  initial begin
    $readmemh("hex/w1.hex", w1);  $readmemh("hex/b1.hex", b1);
    $readmemh("hex/w2.hex", w2);  $readmemh("hex/b2.hex", b2);
    $readmemh("hex/w3.hex", w3);  $readmemh("hex/b3.hex", b3);
  end

  // ---------- Bo dem du lieu giua cac tang ----------
  reg signed [7:0]  x_buf  [0:63];
  reg signed [7:0]  a1_buf [0:55];
  reg signed [11:0] g_buf  [0:7];
  reg signed [11:0] rr_buf [0:1];
  always @(posedge clk) if (x_we) begin
    if (x_waddr[6]) rr_buf[x_waddr[0]]  <= x_wdata;
    else            x_buf[x_waddr[5:0]] <= x_wdata[7:0];
  end

  // ---------- Tang 1: Conv1 + ReLU -> MaxPool -> Requant ----------
  wire [6:0] xa1;  wire [7:0] wa1;  wire [3:0] ba1;
  wire v1, vp;     wire signed [31:0] d1, dp;   wire signed [7:0] q1;
  conv1d #(.L_IN(32), .K(5), .CIN(2), .COUT(4)) u_conv1 (
    .clk(clk), .rst(rst), .start(start),
    .x_addr(xa1), .x_data(x_buf[xa1[5:0]]), .w_addr(wa1), .w_data(w1[wa1[5:0]]),
    .b_addr(ba1), .b_data(b1[ba1[1:0]]), .out_valid(v1), .out_data(d1));
  maxpool u_pool (.clk(clk), .rst(rst), .in_valid(v1), .in_data(d1), .out_valid(vp), .out_data(dp));
  requant #(.M0(`REQ1_M0), .SH(`REQ1_SH)) u_req1 (.a(dp), .q(q1));

  // TODO: ghi q1 vao a1_buf (56 so), du thi bat start2

  // TODO: tang 2: conv1d (14,5,4,8) -> requant -> gap -> g_buf (8 so), du thi bat start3

  // TODO: tang 3: x3 chon giua rr_buf va g_buf; conv1d (10,10,1,2, X_W=12, RELU=0) -> argmax
endmodule
