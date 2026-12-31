// NGAY 7 - Ca mang CNN viet bang vong lap Verilog (mo hinh hanh vi, khong tong hop duoc)
// Muc dich: chung minh so hoc Verilog khop golden Python truoc khi nghi den FSM.
`timescale 1ns/1ps
`include "hex/tham_so.vh"
module tb_mo_hinh;
  localparam N = `N_MAU;
  reg signed [7:0]  x  [0:N*64-1];
  reg signed [11:0] rr [0:N*2-1];
  reg signed [7:0]  w1 [0:39], w2 [0:159], w3 [0:19];
  reg signed [31:0] b1 [0:3],  b2 [0:7],   b3 [0:1];
  reg signed [7:0]  g_a1 [0:N*56-1], g_a2 [0:N*80-1], g_lop [0:N-1];
  reg signed [31:0] g_z [0:N*2-1];
  reg signed [31:0] r1 [0:27], a1 [0:55], a2 [0:79], g [0:9], z [0:1];
  reg signed [31:0] acc;
  integer n, o, i, c, k, lop, loi;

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
      for (o = 0; o < 4; o = o + 1) begin
        for (i = 0; i < 28; i = i + 1) begin                    // Conv1 + ReLU
          acc = b1[o];
          for (c = 0; c < 2; c = c + 1)
            for (k = 0; k < 5; k = k + 1) acc = acc + x[m*64 + c*32 + i + k] * w1[(o*2 + c)*5 + k];
          r1[i] = (acc < 0) ? 0 : acc;
        end
        for (i = 0; i < 14; i = i + 1) begin                    // MaxPool + Requant 1
          acc = (r1[2*i] > r1[2*i+1]) ? r1[2*i] : r1[2*i+1];
          a1[o*14 + i] = requant(acc, `REQ1_M0, `REQ1_SH);
        end
      end
      for (o = 0; o < 8; o = o + 1) begin
        g[o] = 0;
        for (i = 0; i < 10; i = i + 1) begin                    // Conv2 + ReLU + Requant 2
          acc = b2[o];
          for (c = 0; c < 4; c = c + 1)
            for (k = 0; k < 5; k = k + 1) acc = acc + a1[c*14 + i + k] * w2[(o*4 + c)*5 + k];
          a2[o*10 + i] = requant((acc < 0) ? 0 : acc, `REQ2_M0, `REQ2_SH);
          g[o] = g[o] + a2[o*10 + i];                           // GAP = cong 10 vi tri
        end
      end
      g[8] = rr[m*2];  g[9] = rr[m*2 + 1];                      // 2 dac trung RR di thang vao FC
      lop = 0;
      for (o = 0; o < 2; o = o + 1) begin                       // FC + Argmax
        acc = b3[o];
        for (k = 0; k < 10; k = k + 1) acc = acc + g[k] * w3[o*10 + k];
        z[o] = acc;
        if (z[o] > z[lop]) lop = o;
      end
    end
  endtask

  initial begin
    $readmemh("hex/x_test.hex", x);  $readmemh("hex/rr_test.hex", rr);
    $readmemh("hex/w1.hex", w1);  $readmemh("hex/b1.hex", b1);
    $readmemh("hex/w2.hex", w2);  $readmemh("hex/b2.hex", b2);
    $readmemh("hex/w3.hex", w3);  $readmemh("hex/b3.hex", b3);
    $readmemh("hex/g_a1.hex", g_a1); $readmemh("hex/g_a2.hex", g_a2);
    $readmemh("hex/g_z.hex", g_z);   $readmemh("hex/g_lop.hex", g_lop);
    loi = 0;
    for (n = 0; n < N; n = n + 1) begin
      suy_luan(n);
      for (i = 0; i < 56; i = i + 1) if (a1[i] !== g_a1[n*56 + i]) loi = loi + 1;
      for (i = 0; i < 80; i = i + 1) if (a2[i] !== g_a2[n*80 + i]) loi = loi + 1;
      for (i = 0; i < 2; i = i + 1)  if (z[i]  !== g_z[n*2 + i])   loi = loi + 1;
      if (lop !== g_lop[n]) loi = loi + 1;
      if (n == 0) $display("nhip 0: g = %0d %0d %0d %0d %0d %0d %0d %0d | RR %0d %0d   z = %0d %0d   lop = %0d",
                           g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8], g[9], z[0], z[1], lop);
    end
    if (loi == 0) $display("PASS: %0d nhip, %0d phep so sanh, 0 lech", N, N*139);
    else          $display("FAIL: %0d gia tri lech", loi);
    $stop;
  end
endmodule
