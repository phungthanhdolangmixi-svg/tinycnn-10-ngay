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
      t = a * $signed({1'b0, m0});
      t = (t + (64'sd1 <<< (sh - 1))) >>> sh;
      if (t > 127)       requant = 127;
      else if (t < -127) requant = -127;
      else               requant = t[31:0];
    end
  endfunction

  task suy_luan(input integer m);
    begin
      for (i = 0; i < 6; i = i + 1) begin                       // Conv1 + ReLU
        acc = b1[0];
        for (k = 0; k < 3; k = k + 1) acc = acc + x[m*8 + i + k] * w1[k];
        r1[i] = (acc < 0) ? 0 : acc;
      end
      for (i = 0; i < 3; i = i + 1) begin                       // MaxPool + Requant 1
        acc = (r1[2*i] > r1[2*i+1]) ? r1[2*i] : r1[2*i+1];
        a1[i] = requant(acc, `REQ1_M0, `REQ1_SH);
      end
      for (o = 0; o < 3; o = o + 1)                             // Conv2 + ReLU + Requant 2
        for (i = 0; i < 2; i = i + 1) begin
          acc = b2[o];
          for (k = 0; k < 2; k = k + 1) acc = acc + a1[i + k] * w2[o*2 + k];
          a2[o*2 + i] = requant((acc < 0) ? 0 : acc, `REQ2_M0, `REQ2_SH);
        end
      for (o = 0; o < 3; o = o + 1) g[o] = a2[o*2] + a2[o*2 + 1]; // GAP = cong
      lop = 0;
      for (o = 0; o < 4; o = o + 1) begin                       // FC + Argmax
        acc = b3[o];
        for (k = 0; k < 3; k = k + 1) acc = acc + g[k] * w3[o*3 + k];
        z[o] = acc;
        if (z[o] > z[lop]) lop = o;
      end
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
