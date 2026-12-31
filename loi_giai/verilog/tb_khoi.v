// NGAY 8 - Kiem rieng tung khoi: conv1d (200 nhip that + 8 nhip xau nhat), maxpool (tren dong ra cua conv1d), requant (1000 so)
`timescale 1ns/1ps
`include "hex/tham_so.vh"
module tb_khoi;
  localparam N = 208;
  reg clk = 0, rst = 1, start = 0;
  always #5 clk = ~clk;

  reg signed [7:0]  x [0:N*64-1], w1 [0:39], u_q [0:999];
  reg signed [31:0] b1 [0:3], u_r1 [0:N*112-1], u_acc [0:999];
  wire [6:0] xa;  wire [7:0] wa;  wire [3:0] ba;
  wire v, vp;  wire signed [31:0] d, dp;
  integer n, dem, demp, loi_c, loi_r, loi_m, j;
  reg signed [31:0] lon;

  conv1d #(.L_IN(32), .K(5), .CIN(2), .COUT(4)) u_conv (
    .clk(clk), .rst(rst), .start(start),
    .x_addr(xa), .x_data(x[n*64 + xa]), .w_addr(wa), .w_data(w1[wa]),
    .b_addr(ba), .b_data(b1[ba]), .out_valid(v), .out_data(d));
  maxpool u_mp (.clk(clk), .rst(rst), .in_valid(v), .in_data(d), .out_valid(vp), .out_data(dp));

  reg signed [31:0] a;  wire signed [7:0] q;
  requant #(.M0(`REQ1_M0), .SH(`REQ1_SH)) u_rq (.a(a), .q(q));

  always @(negedge clk) if (!rst) begin           // so ngay khi co ket qua
    if (v) begin
      if (d !== u_r1[dem]) loi_c = loi_c + 1;
      dem = dem + 1;
    end
    if (vp) begin
      lon = (u_r1[2*demp] > u_r1[2*demp+1]) ? u_r1[2*demp] : u_r1[2*demp+1];
      if (dp !== lon) loi_m = loi_m + 1;
      demp = demp + 1;
    end
  end

  initial begin
    $readmemh("hex/u_x.hex", x);   $readmemh("hex/w1.hex", w1);
    $readmemh("hex/b1.hex", b1);      $readmemh("hex/u_r1.hex", u_r1);
    $readmemh("hex/u_acc.hex", u_acc); $readmemh("hex/u_q.hex", u_q);
    dem = 0; demp = 0; loi_c = 0; loi_r = 0; loi_m = 0; n = 0;
    repeat (2) @(negedge clk);
    rst = 0;
    for (n = 0; n < N; n = n + 1) begin
      start = 1; @(negedge clk); start = 0;
      repeat (1123) @(negedge clk);               // 1120 MAC + vai chu ky cho ket qua ra het
    end
    for (j = 0; j < 1000; j = j + 1) begin
      a = u_acc[j]; #1;
      if (q !== u_q[j]) loi_r = loi_r + 1;
    end
    $display("conv1d : %0d gia tri, %0d lech", dem, loi_c);
    $display("maxpool: %0d gia tri, %0d lech", demp, loi_m);
    $display("requant: 1000 gia tri, %0d lech", loi_r);
    if (loi_c + loi_m + loi_r == 0 && dem == N*112 && demp == N*56) $display("PASS");
    else $display("FAIL");
    $stop;
  end
endmodule
