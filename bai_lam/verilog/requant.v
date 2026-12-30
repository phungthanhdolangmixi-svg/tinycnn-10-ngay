// NGAY 8 - Requant: 32 bit -> 8 bit bang nhan M0, cong nua, dich phai SH, kep. Mach to hop.
module requant #(
  parameter [15:0] M0 = 16'd1,
  parameter        SH = 1
)(
  input  wire signed [31:0] a,
  output wire signed [7:0]  q
);
  // TODO: tich 49 bit co dau; cong 2^(SH-1); dich phai so hoc >>>; kep ve [-127, 127]
endmodule
