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

  reg [5:0] n1;  reg start2;
  always @(posedge clk) begin
    start2 <= 0;
    if (rst) n1 <= 0;
    else if (vp) begin
      a1_buf[n1] <= q1;
      n1     <= (n1 == 55) ? 6'd0 : n1 + 6'd1;
      start2 <= (n1 == 55);
    end
  end

  // ---------- Tang 2: Conv2 + ReLU -> Requant -> GAP ----------
  wire [6:0] xa2;  wire [7:0] wa2;  wire [3:0] ba2;
  wire v2, vg;     wire signed [31:0] d2;   wire signed [7:0] q2;   wire signed [11:0] dg;
  conv1d #(.L_IN(14), .K(5), .CIN(4), .COUT(8)) u_conv2 (
    .clk(clk), .rst(rst), .start(start2),
    .x_addr(xa2), .x_data(a1_buf[xa2[5:0]]), .w_addr(wa2), .w_data(w2[wa2]),
    .b_addr(ba2), .b_data(b2[ba2[2:0]]), .out_valid(v2), .out_data(d2));
  requant #(.M0(`REQ2_M0), .SH(`REQ2_SH)) u_req2 (.a(d2), .q(q2));
  gap #(.N(10)) u_gap (.clk(clk), .rst(rst), .in_valid(v2), .in_data(q2), .out_valid(vg), .out_data(dg));

  reg [2:0] n2;  reg start3;
  always @(posedge clk) begin
    start3 <= 0;
    if (rst) n2 <= 0;
    else if (vg) begin
      g_buf[n2] <= dg;
      n2     <= n2 + 3'd1;              // 3 bit: 7 + 1 tu quay ve 0
      start3 <= (n2 == 7);
    end
  end

  // ---------- Tang 3: FC (10 so vao: 8 GAP + 2 RR) -> Argmax ----------
  wire [6:0] xa3;  wire [7:0] wa3;  wire [3:0] ba3;
  wire v3;         wire signed [31:0] d3;
  wire signed [11:0] x3 = xa3[3] ? rr_buf[xa3[0]] : g_buf[xa3[2:0]];
  conv1d #(.L_IN(10), .K(10), .CIN(1), .COUT(2), .X_W(12), .RELU(0)) u_fc (
    .clk(clk), .rst(rst), .start(start3),
    .x_addr(xa3), .x_data(x3), .w_addr(wa3), .w_data(w3[wa3[4:0]]),
    .b_addr(ba3), .b_data(b3[ba3[0]]), .out_valid(v3), .out_data(d3));
  argmax #(.C(2)) u_arg (.clk(clk), .rst(rst), .in_valid(v3), .in_data(d3), .done(done), .lop(lop));
endmodule
