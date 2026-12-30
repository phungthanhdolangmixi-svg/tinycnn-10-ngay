// NGAY 7 - Kiem MAC bang cua so dau tien cua Conv1, va bay "quen signed"
`timescale 1ns/1ps
module tb_mac;
  reg clk = 0, xoa = 0, cho = 0;
  reg signed [7:0]  x = 0, w = 0;
  reg signed [31:0] bias = 0;
  wire signed [31:0] acc;
  reg signed [7:0]  vx [0:15999];
  reg signed [7:0]  vw [0:2];
  reg signed [31:0] vb [0:0];
  reg [7:0] ux;                       // cung 8 bit nhung KHONG dau
  integer k, dung, sai;

  mac dut (.clk(clk), .xoa(xoa), .cho(cho), .x(x), .w(w), .bias(bias), .acc(acc));
  always #5 clk = ~clk;

  initial begin
    $readmemh("hex/x_test.hex", vx);
    $readmemh("hex/w1.hex", vw);
    $readmemh("hex/b1.hex", vb);
    @(negedge clk); xoa = 1; bias = vb[0];
    @(negedge clk); xoa = 0; cho = 1;
    $display("nap bias: acc = %0d", acc);
    dung = vb[0]; sai = vb[0];
    for (k = 0; k < 3; k = k + 1) begin
      x = vx[k]; w = vw[k]; ux = vx[k];
      @(negedge clk);
      dung = dung + vx[k] * vw[k];
      sai  = sai + ux * vw[k];        // ux khong dau keo ca phep nhan thanh khong dau
      $display("k=%0d: %0d * %0d  ->  acc = %0d   (quen signed: %0d)", k, x, w, acc, sai);
    end
    cho = 0;
    if (acc === dung) $display("PASS: acc = %0d", acc);
    else              $display("FAIL: acc = %0d, can %0d", acc, dung);
    $stop;
  end
endmodule
