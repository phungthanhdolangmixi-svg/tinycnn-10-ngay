// NGAY 9 - TOP: noi cac khoi thanh mang hoan chinh
`include "hex/tham_so.vh"
module tinycnn (
  input  wire              clk,
  input  wire              rst,
  input  wire              x_we,       // host ghi 8 diem vao
  input  wire [2:0]        x_waddr,
  input  wire signed [7:0] x_wdata,
  input  wire              start,
  output wire              done,
  output wire [1:0]        lop
);
  // ---------- ROM tham so: nap tu file HEX cua Ngay 6 ----------
  reg signed [7:0]  w1 [0:2], w2 [0:5], w3 [0:11];
  reg signed [31:0] b1 [0:0], b2 [0:2], b3 [0:3];
  initial begin
    $readmemh("hex/w1.hex", w1);  $readmemh("hex/b1.hex", b1);
    $readmemh("hex/w2.hex", w2);  $readmemh("hex/b2.hex", b2);
    $readmemh("hex/w3.hex", w3);  $readmemh("hex/b3.hex", b3);
  end

  // ---------- Bo dem du lieu giua cac tang ----------
  reg signed [7:0] x_buf  [0:7];
  reg signed [7:0] a1_buf [0:2];
  reg signed [8:0] g_buf  [0:2];
  always @(posedge clk) if (x_we) x_buf[x_waddr] <= x_wdata;

  wire [3:0] xa1, wa1;  wire [1:0] ba1;
  wire v1, vp;          wire signed [31:0] d1, dp;   wire signed [7:0] q1;
  conv1d #(.L_IN(8), .K(3), .COUT(1)) u_conv1 (
    .clk(clk), .rst(rst), .start(start),
    .x_addr(xa1), .x_data(x_buf[xa1[2:0]]), .w_addr(wa1), .w_data(w1[wa1[1:0]]),
    .b_addr(ba1), .b_data(b1[0]), .out_valid(v1), .out_data(d1));
  maxpool u_pool (.clk(clk), .rst(rst), .in_valid(v1), .in_data(d1), .out_valid(vp), .out_data(dp));
  requant #(.M0(`REQ1_M0), .SH(`REQ1_SH)) u_req1 (.a(dp), .q(q1));

  reg [1:0] n1;  reg start2;
  always @(posedge clk) begin
    start2 <= 0;
    if (rst) n1 <= 0;
    else if (vp) begin
      a1_buf[n1] <= q1;
      n1     <= (n1 == 2) ? 2'd0 : n1 + 2'd1;
      start2 <= (n1 == 2);
    end
  end

  wire [3:0] xa2, wa2;  wire [1:0] ba2;
  wire v2, vg;          wire signed [31:0] d2;   wire signed [7:0] q2;   wire signed [8:0] dg;
  conv1d #(.L_IN(3), .K(2), .COUT(3)) u_conv2 (
    .clk(clk), .rst(rst), .start(start2),
    .x_addr(xa2), .x_data(a1_buf[xa2[1:0]]), .w_addr(wa2), .w_data(w2[wa2[2:0]]),
    .b_addr(ba2), .b_data(b2[ba2]), .out_valid(v2), .out_data(d2));
  requant #(.M0(`REQ2_M0), .SH(`REQ2_SH)) u_req2 (.a(d2), .q(q2));
  gap u_gap (.clk(clk), .rst(rst), .in_valid(v2), .in_data(q2), .out_valid(vg), .out_data(dg));

  reg [1:0] n2;  reg start3;
  always @(posedge clk) begin
    start3 <= 0;
    if (rst) n2 <= 0;
    else if (vg) begin
      g_buf[n2] <= dg;
      n2     <= (n2 == 2) ? 2'd0 : n2 + 2'd1;
      start3 <= (n2 == 2);
    end
  end

  wire [3:0] xa3, wa3;  wire [1:0] ba3;
  wire v3;              wire signed [31:0] d3;
  conv1d #(.L_IN(3), .K(3), .COUT(4), .X_W(9), .RELU(0)) u_fc (
    .clk(clk), .rst(rst), .start(start3),
    .x_addr(xa3), .x_data(g_buf[xa3[1:0]]), .w_addr(wa3), .w_data(w3[wa3]),
    .b_addr(ba3), .b_data(b3[ba3]), .out_valid(v3), .out_data(d3));
  argmax u_arg (.clk(clk), .rst(rst), .in_valid(v3), .in_data(d3), .done(done), .lop(lop));
endmodule
