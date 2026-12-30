// NGAY 7 - Ca mang CNN viet bang vong lap Verilog (mo hinh hanh vi, khong tong hop duoc)
// Muc dich: chung minh so hoc Verilog khop golden Python truoc khi nghi den FSM.
`timescale 1ns/1ps
`include "hex/tham_so.vh"
module tb_mo_hinh;
  localparam N = 2000;
  reg signed [7:0]  x  [0:N*8-1];
  reg signed [7:0]  w1 [0:2],  w2 [0:5],  w3 [0:11];
  reg signed [31:0] b1 [0:0],  b2 [0:2],  b3 [0:3];
  reg signed [7:0]  g_a1 [0:N*3-1], g_a2 [0:N*6-1], g_lop [0:N-1];
  reg signed [31:0] g_r1 [0:N*6-1], g_z [0:N*4-1];
  reg signed [31:0] r1 [0:5], a1 [0:2], a2 [0:5], g [0:2], z [0:3];
  reg signed [31:0] acc;
  integer n, o, i, k, lop, loi;

  function signed [31:0] requant(input signed [31:0] a, input [15:0] m0, input integer sh);
    reg signed [63:0] t;
    begin
      // TODO: t = a * m0 (nho them bit 0 de m0 la so duong co dau); cong 2^(sh-1); dich phai so hoc; kep +-127
    end
  endfunction

  task suy_luan(input integer m);
    begin
      // TODO: Conv1+ReLU -> MaxPool+Requant -> Conv2+ReLU+Requant -> GAP (cong) -> FC -> Argmax
    end
  endtask

  initial begin
    $readmemh("hex/x_test.hex", x);
    $readmemh("hex/w1.hex", w1);  $readmemh("hex/b1.hex", b1);
    $readmemh("hex/w2.hex", w2);  $readmemh("hex/b2.hex", b2);
    $readmemh("hex/w3.hex", w3);  $readmemh("hex/b3.hex", b3);
    $readmemh("hex/g_r1.hex", g_r1); $readmemh("hex/g_a1.hex", g_a1);
    $readmemh("hex/g_a2.hex", g_a2); $readmemh("hex/g_z.hex", g_z);
    $readmemh("hex/g_lop.hex", g_lop);
    loi = 0;
    for (n = 0; n < N; n = n + 1) begin
      suy_luan(n);
      for (i = 0; i < 6; i = i + 1) if (r1[i] !== g_r1[n*6 + i]) loi = loi + 1;
      for (i = 0; i < 3; i = i + 1) if (a1[i] !== g_a1[n*3 + i]) loi = loi + 1;
      for (i = 0; i < 6; i = i + 1) if (a2[i] !== g_a2[n*6 + i]) loi = loi + 1;
      for (i = 0; i < 4; i = i + 1) if (z[i]  !== g_z[n*4 + i])  loi = loi + 1;
      if (lop !== g_lop[n]) loi = loi + 1;
      if (n == 0) $display("mau 0: a1 = %0d %0d %0d   z = %0d %0d %0d %0d   lop = %0d",
                           a1[0], a1[1], a1[2], z[0], z[1], z[2], z[3], lop);
    end
    if (loi == 0) $display("PASS: %0d mau, %0d phep so sanh, 0 lech", N, N*20);
    else          $display("FAIL: %0d gia tri lech", loi);
    $stop;
  end
endmodule
