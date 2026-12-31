// NGAY 9-10 - He thong: moi nhip test, so tung tang voi golden, dem chu ky, ghi hw_out.txt
`timescale 1ns/1ps
`include "hex/tham_so.vh"
module tb_tinycnn;
  localparam N = `N_MAU;
  reg clk = 0, rst = 1, x_we = 0, start = 0;
  reg [6:0] x_waddr = 0;  reg signed [11:0] x_wdata = 0;
  wire done;  wire [1:0] lop;
  always #5 clk = ~clk;

  tinycnn dut (.clk(clk), .rst(rst), .x_we(x_we), .x_waddr(x_waddr), .x_wdata(x_wdata),
               .start(start), .done(done), .lop(lop));

  reg signed [7:0]  x [0:N*64-1], g_a1 [0:N*56-1], g_a2 [0:N*80-1], g_lop [0:N-1], y [0:N-1];
  reg signed [11:0] rr [0:N*2-1];
  reg signed [31:0] g_z [0:N*2-1];
  integer n, t, f, ck, loi1, loi2, loi3, loi4, d1, d2, d3, tp, tn, fp, fn;

  always @(negedge clk) if (!rst) begin           // nghe len ket qua tung tang
    if (dut.vp) begin if (dut.q1 !== g_a1[d1]) loi1 = loi1 + 1; d1 = d1 + 1; end
    if (dut.v2) begin if (dut.q2 !== g_a2[d2]) loi2 = loi2 + 1; d2 = d2 + 1; end
    if (dut.v3) begin if (dut.d3 !== g_z[d3])  loi3 = loi3 + 1; d3 = d3 + 1; end
  end

  initial begin
    $readmemh("hex/x_test.hex", x);  $readmemh("hex/rr_test.hex", rr);
    $readmemh("hex/y_test.hex", y);  $readmemh("hex/g_lop.hex", g_lop);
    $readmemh("hex/g_a1.hex", g_a1); $readmemh("hex/g_a2.hex", g_a2);
    $readmemh("hex/g_z.hex", g_z);
    f = $fopen("hw_out.txt", "w");
    loi1 = 0; loi2 = 0; loi3 = 0; loi4 = 0; d1 = 0; d2 = 0; d3 = 0; tp = 0; tn = 0; fp = 0; fn = 0;
    repeat (2) @(negedge clk);
    rst = 0;
    for (n = 0; n < N; n = n + 1) begin
      x_we = 1;
      for (t = 0; t < 66; t = t + 1) begin
        x_waddr = t;
        if (t < 64) x_wdata = x[n*64 + t]; else x_wdata = rr[n*2 + t - 64];
        @(negedge clk);
      end
      x_we = 0;
      start = 1; ck = 0;
      while (!done && ck < 10000) begin @(negedge clk); start = 0; ck = ck + 1; end
      if (lop !== g_lop[n]) loi4 = loi4 + 1;
      if (y[n] == 1) begin if (lop == 1) tp = tp + 1; else fn = fn + 1; end
      else           begin if (lop == 1) fp = fp + 1; else tn = tn + 1; end
      $fdisplay(f, "%0d %0d", lop, ck);
      if (n < 3) $display("nhip %0d: lop = %0d  nhan = %0d  %0d chu ky", n, lop, y[n], ck);
      @(negedge clk);
    end
    $fclose(f);
    $display("tang 1: %0d gia tri, %0d lech", d1, loi1);
    $display("tang 2: %0d gia tri, %0d lech", d2, loi2);
    $display("FC    : %0d gia tri, %0d lech", d3, loi3);
    $display("lop   : %0d nhip, %0d lech golden", N, loi4);
    $display("nhip V: dung %0d, bo sot %0d   khong V: dung %0d, bao nham %0d", tp, fn, tn, fp);
    if (loi1+loi2+loi3+loi4 == 0 && d1 == N*56 && d2 == N*80 && d3 == N*2) $display("PASS");
    else $display("FAIL");
    $stop;
  end
endmodule
